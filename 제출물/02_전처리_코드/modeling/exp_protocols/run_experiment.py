"""Every team x input setting (each run covers both protocols and all four models), then one summary table.

  tabular        : shared encoder, weather branch only          (pipeline.py --no-image)
  tabular_image  : shared encoder, weather + image branches     (pipeline.py)

Usage:  python run_experiment.py [--full] [--device cuda] [--teams heavy_rain heavy_snow wildfire]
                                 [--settings tabular tabular_image] [--splits split11 pooled]
                                 [--models logistic forest xgboost cnn dummy]
Finished runs (results/runs/<team>__<setting>/done) are skipped only when the recorded run options
(resolved config, data/image file size+mtime, splits, models) match; otherwise the script stops and asks
for another --out or for the old folder to be removed. Unfinished folders are moved to runs_incomplete/.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.data import config, resolve  # noqa: E402

SETTINGS = {"tabular": ["--no-image"], "tabular_image": []}


def file_stamp(path):
    path = resolve(path)
    return dict(path=str(path), size=path.stat().st_size, mtime=int(path.stat().st_mtime)) if path.exists() else None


def signature(config_path, setting, args):
    """Everything that changes a run's results (device is left out: cpu/cuda give the same protocol)."""
    base, cfg = config(config_path)
    image = cfg.get("image")
    sig = dict(config=cfg, setting=setting, splits=sorted(args.splits or ["pooled", "split11"]),
               models=sorted(args.models or ["cnn", "dummy", "forest", "logistic", "xgboost"]),
               data=file_stamp(base / cfg["path"]), image=file_stamp(base / image["path"]) if image else None)
    text = json.dumps(sig, sort_keys=True, default=str, ensure_ascii=False)
    return dict(sig, sha256=hashlib.sha256(text.encode()).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--teams", nargs="+", default=["heavy_rain", "heavy_snow", "wildfire"])
    p.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    p.add_argument("--splits", nargs="+", choices=["split11", "pooled"])
    p.add_argument("--models", nargs="+", choices=["logistic", "forest", "xgboost", "cnn", "dummy"])
    p.add_argument("--full", action="store_true", help="full team data (configs/full/, default output results_full/)")
    p.add_argument("--out")
    args = p.parse_args()
    out = HERE / (args.out or ("results_full" if args.full else "results"))
    configs = HERE / "configs" / ("full" if args.full else "")
    out.mkdir(exist_ok=True)
    if "tabular_image" in args.settings and not (HERE / "data/image/heavy_rain.parquet").exists():
        subprocess.run([sys.executable, str(HERE / "prepare_nasa.py")], check=True)
    for team in args.teams:
        for name in args.settings:
            target = out / "runs" / f"{team}__{name}"
            sig = signature(configs / f"{team}.yaml", name, args)
            done = target / "done"
            if done.exists():
                try:
                    previous = json.loads(done.read_text()).get("sha256")
                except json.JSONDecodeError:
                    previous = None  # marker from the old version: options unknown
                if previous == sig["sha256"]:
                    print(f"skip {team} {name} (finished with the same options)", flush=True)
                    continue
                sys.exit(f"{target} was finished with different or unknown options "
                         f"(config, data, splits or models). Use another --out or delete that folder.")
            if target.exists():  # an interrupted run: keep it for inspection, out of the summary
                aside = out / "runs_incomplete" / f"{target.name}_{int(time.time())}"
                aside.parent.mkdir(exist_ok=True)
                shutil.move(str(target), str(aside))
                print(f"moved unfinished {target.name} -> {aside}", flush=True)
            start = time.time()
            cmd = [sys.executable, str(HERE / "pipeline.py"), "--config", str(configs / f"{team}.yaml"),
                   "--output", str(target), "--device", args.device, *SETTINGS[name],
                   *(["--split", *args.splits] if args.splits else []),
                   *(["--model", *args.models] if args.models else [])]
            print(f"[{time.strftime('%H:%M:%S')}] {team} {name}", flush=True)
            with open(out / f"{team}__{name}.log", "w") as log:
                subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=True)
            done.write_text(json.dumps(dict(sig, seconds=round(time.time() - start)), indent=1,
                                       default=str, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"    done in {time.time() - start:.0f}s", flush=True)
    collect(out)


def collect(out):
    full, image = [], []
    for run in sorted((out / "runs").glob("*__*")):
        if not (run / "done").exists():
            continue
        team, setting = run.name.split("__", 1)
        for case in run.iterdir():
            if not (case / "metrics.csv").exists():
                continue
            full.append(pd.read_csv(case / "metrics.csv").assign(team=team, setting=setting))
            if (case / "metrics_image_window.csv").exists():
                image.append(pd.read_csv(case / "metrics_image_window.csv").assign(team=team, setting=setting))
    if not full:
        return
    cols = ["team", "setting", "split_strategy", "model_name", "n", "AUPRC_AP", "AUROC", "recall", "precision", "F1"]
    full = pd.concat(full)[cols].sort_values(cols[:4])
    full.to_csv(out / "summary_all_test_rows.csv", index=False)
    if image:
        icols = ["team", "setting", "split_strategy", "model_name", "n", "positives", "keys_sha",
                 "AUPRC_AP", "AUROC", "recall", "F1"]
        image = pd.concat(image)[icols].sort_values(icols[:4])
        image.to_csv(out / "summary_image_window_rows.csv", index=False)
        paired(image).to_csv(out / "summary_image_window_paired.csv", index=False)
    wide = full.pivot_table(index=["team", "model_name"], columns=["split_strategy", "setting"], values="AUPRC_AP")
    wide.to_csv(out / "summary_ap_wide.csv")
    print(wide.round(4).to_string())


def paired(image):
    """Image-window rows, tabular vs tabular_image side by side. Both runs mark these rows from the same
    image table, so n and positives must agree; a row with same_keys=False must not be compared."""
    keys = ["team", "split_strategy", "model_name"]
    wide = image.pivot(index=keys, columns="setting", values=["n", "positives", "keys_sha", "AUPRC_AP", "AUROC"])
    wide.columns = [f"{v}_{s}" for v, s in wide.columns]
    wide = wide.reset_index()
    if {"keys_sha_tabular", "keys_sha_tabular_image"} <= set(wide):
        wide["same_keys"] = wide.keys_sha_tabular.eq(wide.keys_sha_tabular_image)
        wide["AP_gain_image"] = wide.AUPRC_AP_tabular_image - wide.AUPRC_AP_tabular
    return wide


if __name__ == "__main__":
    main()
