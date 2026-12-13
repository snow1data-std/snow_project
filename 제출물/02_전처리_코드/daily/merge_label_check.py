"""팀원 4명이 채운 정답확인_N_이름.csv를 하나로 합침

입력: data/daily/label_check/정답확인_전체.csv (원래 값)
      data/daily/label_check/정답확인_1~4_이름.csv (check_note만 가져옴)
출력: data/daily/label_check/정답확인_결합.csv
      data/daily/label_check/정답확인_집계.csv
      data/daily/2조_ 폭설 피해 정답표/snow_label_diff_2084.xlsx, .csv
      (피해 Flag 1, 피해 여부 0인 행과 그 이유, 조교님 제출용)
"""
from pathlib import Path
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

D = Path(__file__).resolve().parents[2] / "data/daily/label_check"
OUT = Path(__file__).resolve().parents[2] / "data/daily/2조_ 폭설 피해 정답표"
KEY = ["date", "dong_code", "disaster_id", "damage_source"]
JUDGES = ["확인됨", "확인됨-늦은 등록", "확인 불가", "오류 의심"]


def read(path):
    """첫 줄 한국어 설명은 건너뛰고 읽음 (CSV UTF-8, 일반 CSV 모두)"""
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(path, skiprows=1, dtype=str, keep_default_na=False, encoding=enc)
        except UnicodeDecodeError:
            pass
    raise ValueError(f"인코딩을 읽지 못함: {path}")


def main():
    base = read(D / "정답확인_전체.csv").drop(columns="check_note")
    with open(D / "정답확인_전체.csv", encoding="utf-8-sig") as f:
        kor = f.readline().rstrip("\r\n")

    notes = []
    for n in range(1, 5):
        files = sorted(D.glob(f"정답확인_{n}_*.csv"))
        assert len(files) == 1, f"정답확인_{n}_이름.csv가 1개가 아님: {files}"
        t = read(files[0])[KEY + ["check_note"]]
        t["checker"] = files[0].stem.split("_")[-1]
        notes.append(t)
    notes = pd.concat(notes)
    assert not notes.duplicated(KEY).any(), "여러 파일에 같은 행이 있음"

    m = base.merge(notes, on=KEY, how="left", validate="1:1")
    assert m["check_note"].notna().all(), "확인 안 된 행이 있음"
    m["check_note"] = m["check_note"].str.strip()
    m["check_result"] = m["check_note"].str.extract(r"^(확인됨-늦은 등록|확인됨|확인 불가|오류 의심)")[0]
    assert m["check_result"].notna().all(), m.loc[m["check_result"].isna(), ["date", "dong_name", "check_note"]]

    with open(D / "정답확인_결합.csv", "w", encoding="utf-8-sig", newline="") as f:
        f.write(kor + ",확인자,판정\n")
        m.to_csv(f, index=False)

    g = pd.crosstab(m["check_result"], m["damage_occurrence"].map({"1": "피해여부 1 (시작일)", "0": "피해여부 0 (뒤 기록)"}),
                    margins=True, margins_name="합계").reindex(JUDGES + ["합계"])
    g.to_csv(D / "정답확인_집계.csv", encoding="utf-8-sig")
    print(f"결합: {len(m)}행")
    print(g.to_string())
    print(pd.crosstab(m["checker"], m["check_result"]).reindex(columns=JUDGES).to_string())
    write_diff(m)


DIFF_COLS = [
    ("date", "피해 기록일 (원본 그대로)"),
    ("dong_name", "행정동"),
    ("dong_code", "행정동 코드"),
    ("disaster_id", "재난번호 (2개 이상이면 ;로 구분, 엑셀 날짜 변환 방지로 '호'를 붙임)"),
    ("damage_source", "출처 (private = 사유시설 피해)"),
    ("damage_flag", "피해 Flag (피해 기록이 있는 날 = 1)"),
    ("damage_occurrence", "피해 여부 (같은 재난·같은 동 첫 기록일만 1, 모델 정답)"),
    ("first_record_date", "같은 재난·같은 동의 첫 기록일"),
    ("days_from_first", "첫 기록일 뒤 며칠째 기록인지"),
    ("zero_reason", "피해 여부를 0으로 둔 이유"),
    ("snow_today_cm", "그날 신적설 (cm)"),
    ("snow_prev7_cm", "전날까지 7일 중 최대 신적설 (cm)"),
    ("snow_depth_cm", "그날 최대 적설심 (cm)"),
    ("reg_date", "피해 등록일 (원본)"),
    ("reg_gap_days", "등록일 - 기록일 (일)"),
    ("warn_position", "대설특보 기간과의 위치"),
    ("check_result", "팀 확인 판정"),
    ("check_note", "팀 확인 근거"),
]
RESULT_DESC = {
    "확인됨": "그날 신적설 0.3cm 이상, 쌓인 눈 1cm 이상, 또는 대설특보 기간 안 기록",
    "확인됨-늦은 등록": "그날 눈은 없지만 며칠 전 눈·특보 뒤 기록 (눈 온 뒤 늦게 기록·등록된 것으로 봄)",
    "확인 불가": "관측 자료로 그날이나 가까운 날의 눈을 확인하지 못함",
    "오류 의심": "기록일과 등록일이 크게 어긋나 날짜 입력 오류로 보임",
}


def write_diff(m):
    """피해 Flag 1, 피해 여부 0인 행만 뽑아 이유와 팀 확인 결과를 붙임"""
    d = m[(m["damage_flag"] == "1") & (m["damage_occurrence"] == "0")].copy()
    d["zero_reason"] = ("같은 재난 같은 동 첫 기록(" + d["first_record_date"] + ") "
                        + d["days_from_first"] + "일 뒤 기록이라 피해 여부 0")
    d = d[[c for c, _ in DIFF_COLS]].sort_values(["disaster_id", "dong_code", "date"])
    for c in ["damage_flag", "damage_occurrence", "days_from_first", "reg_gap_days"]:
        d[c] = pd.to_numeric(d[c]).astype("Int64")
    for c in ["snow_today_cm", "snow_prev7_cm", "snow_depth_cm"]:
        d[c] = pd.to_numeric(d[c])
    d.to_csv(OUT / "snow_label_diff_2084.csv", index=False, encoding="utf-8-sig")

    days = d["days_from_first"]
    gap = pd.cut(days, [0, 3, 7, 14, 30, 10000], labels=["1~3일", "4~7일", "8~14일", "15~30일", "31일 이상"])
    n_multi = d["disaster_id"].str.contains(";").sum()
    lines = [
        ["피해 Flag 1, 피해 여부 0인 2,084행 설명 (2조 폭설 피해)"],
        [],
        ["1. 두 칸의 차이"],
        ["피해 Flag (damage_flag)", "공식 피해 기록이 있는 날은 모두 1 (0원 기록 포함, 기록일은 원본 그대로)"],
        ["피해 여부 (damage_occurrence)", "같은 재난번호·같은 행정동에서 가장 처음 기록된 날만 1 (모델 정답)"],
        ["두 칸이 다른 행", f"{len(d):,}행, 모두 피해 Flag 1 · 피해 여부 0 (반대인 행은 0행)"],
        ["이유", "같은 재난의 두 번째 이후 기록이라 새로 피해가 시작된 날로 보지 않음"],
        ["출처", f"모두 사유시설 피해 기록 (고속도로 눈길 사고는 사고일마다 피해 여부 1이라 해당 없음)"],
        ["재난번호 2개 이상", f"{n_multi}행 (같은 날 같은 동에 두 재난의 기록이 함께 있음, 첫 기록일은 더 이른 재난 기준)"],
        [],
        ["2. 첫 기록일 뒤 며칠째 기록인지", "행 수"],
    ] + [[k, int(v)] for k, v in gap.value_counts().sort_index().items()] + [
        [],
        ["3. 팀 확인 결과", "행 수", "뜻"],
    ] + [[k, int((d["check_result"] == k).sum()), RESULT_DESC[k]] for k in JUDGES] + [
        [],
        ["확인 방법", "팀원 4명이 피해 Flag 1인 3,516행을 재난번호·시군구 단위로 나누어, 그 동의 신적설·적설심, 대설특보 기간, 등록일과 비교함"],
        ["", "그 동에 눈이 없으면 같은 재난·같은 시군구에 기록일 전 30일 안 신적설 1cm 이상인 날이 있는지 확인함"],
        ["", "판정과 관계없이 정답(피해 Flag, 피해 여부)은 고치지 않음"],
        [],
        ["4. 칸 설명 (2084행 시트)", "뜻"],
    ] + [[c, k] for c, k in DIFF_COLS]

    with pd.ExcelWriter(OUT / "snow_label_diff_2084.xlsx", engine="openpyxl") as w:
        pd.DataFrame(lines).to_excel(w, sheet_name="설명", index=False, header=False)
        d.to_excel(w, sheet_name="2084행", index=False)
        ws = w.sheets["설명"]
        ws.column_dimensions["A"].width = 32
        ws.column_dimensions["B"].width = 95
        ws.column_dimensions["C"].width = 80
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                v = str(cell.value or "")
                if cell.column == 1 and (v[:2] in ("1.", "2.", "3.", "4.") or row[0].row == 1):
                    cell.font = Font(bold=True, size=13 if row[0].row == 1 else 11)
        ws2 = w.sheets["2084행"]
        ws2.freeze_panes = "B2"
        widths = {"date": 11, "dong_name": 10, "dong_code": 10, "disaster_id": 18, "first_record_date": 12,
                  "zero_reason": 48, "warn_position": 14, "check_result": 15, "check_note": 90, "reg_date": 11}
        for i, (c, _) in enumerate(DIFF_COLS, start=1):
            col = ws2.cell(row=1, column=i).column_letter
            ws2.column_dimensions[col].width = widths.get(c, 9)
            ws2.cell(row=1, column=i).font = Font(bold=True)
            ws2.cell(row=1, column=i).fill = PatternFill("solid", fgColor="DDEBF7")
        ws2.auto_filter.ref = ws2.dimensions
    print(f"조교님 제출 파일: {len(d)}행")
    print(d["check_result"].value_counts().reindex(JUDGES).to_string())


if __name__ == "__main__":
    main()
