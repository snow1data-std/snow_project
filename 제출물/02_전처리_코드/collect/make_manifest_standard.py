"""
Bronze 수집 기록(manifest.jsonl)을 표준 manifest 표(manifest_standard.csv)로 정리 (11/28 추가)

- 대상: 새로 모은 Bronze 2종 (축산 농장 인허가, SGIS 농가 통계)
- 원본 manifest.jsonl은 그대로 두고, 같은 폴더에 manifest_standard.csv를 새로 씀
- 한 파일을 여러 번 받은 경우(504 재시도 등) 마지막 기록만 남기고, 시도 횟수는 attempts 칸에 적음
- 파일 해시(sha256)는 지금 디스크에 있는 파일로 계산
- 요청 값(request_params_redacted)에는 인증키가 원래 들어 있지 않음 (키는 .env에서만 읽음)

실행: python src/collect/make_manifest_standard.py
"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data" / "bronze" / "reference"

SETS = [
    {
        "folder": REF / "livestock_farms",
        "dataset_id": "livestock_farms",
        "provider": "행정안전부 (공공데이터포털 data.go.kr)",
        "dataset_name": "축산업 인허가 정보 (livestock_farming_v2/info_v2)",
        "license_url": "https://www.data.go.kr",
        "license_note": "공공데이터포털 이용허락범위 표기를 따름",
        "ok": lambda r: r.get("http_status") == 200 and str(r.get("result")) in ("0", "00"),
        "result_code": lambda r: r.get("result"),
    },
    {
        "folder": REF / "sgis_farmhousehold" / "2020",
        "dataset_id": "sgis_farmhousehold_2020",
        "provider": "통계청 SGIS (sgis.kostat.go.kr)",
        "dataset_name": "농림어업총조사 농가 통계 2020 (stats/farmhousehold)",
        "license_url": "https://sgis.kostat.go.kr",
        "license_note": "SGIS 오픈 API 이용 약관을 따름",
        "ok": lambda r: r.get("http_status") == 200 and r.get("errCd") == 0,
        "result_code": lambda r: r.get("errCd"),
    },
    {
        "folder": REF / "sgis_farmhousehold" / "2025",
        "dataset_id": "sgis_farmhousehold_2025",
        "provider": "통계청 SGIS (sgis.kostat.go.kr)",
        "dataset_name": "농림어업총조사 농가 통계 2025 (stats/farmhousehold) - 제공 안 됨",
        "license_url": "https://sgis.kostat.go.kr",
        "license_note": "SGIS 오픈 API 이용 약관을 따름",
        "ok": lambda r: r.get("http_status") == 200 and r.get("errCd") == 0,
        "result_code": lambda r: r.get("errCd"),
    },
]

COLS = ["dataset_id", "file", "provider", "dataset_name", "endpoint", "request_params_redacted", "http_status",
        "result_code", "status", "n_rows", "total_count", "attempts", "bytes", "sha256", "collected_at",
        "license_url", "license_note"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    for s in SETS:
        man = s["folder"] / "manifest.jsonl"
        if not man.exists():
            print("없음:", man)
            continue
        last, tries = {}, {}
        for line in man.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            last[r["file"]] = r
            tries[r["file"]] = tries.get(r["file"], 0) + 1
        rows = []
        for fn, r in sorted(last.items()):
            p = s["folder"] / fn
            rows.append({
                "dataset_id": s["dataset_id"], "file": fn, "provider": s["provider"], "dataset_name": s["dataset_name"],
                "endpoint": r.get("endpoint"),
                "request_params_redacted": json.dumps(r.get("params", {}), ensure_ascii=False, sort_keys=True),
                "http_status": r.get("http_status"), "result_code": s["result_code"](r),
                "status": "ok" if s["ok"](r) else "failed",
                "n_rows": r.get("n_rows"), "total_count": r.get("total_count", ""), "attempts": tries[fn],
                "bytes": p.stat().st_size if p.exists() else "", "sha256": sha256(p) if p.exists() else "",
                "collected_at": r.get("collected_at"), "license_url": s["license_url"], "license_note": s["license_note"],
            })
        out = s["folder"] / "manifest_standard.csv"
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        n_ok = sum(r["status"] == "ok" for r in rows)
        n_rows = sum(int(r["n_rows"] or 0) for r in rows if r["status"] == "ok")
        print(f"{s['dataset_id']}: 파일 {len(rows)}개 (정상 {n_ok}, 실패 {len(rows) - n_ok}), 행 합 {n_rows:,} → {out.name}")


if __name__ == "__main__":
    main()
