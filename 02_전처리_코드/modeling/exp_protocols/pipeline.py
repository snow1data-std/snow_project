"""One team, one input setting: validate -> windows -> per protocol, per fold: encoder -> 4 models -> scores.

  python pipeline.py --config configs/heavy_snow.yaml --output outputs/snow_01               # tabular + image
  python pipeline.py --config configs/heavy_snow.yaml --output outputs/snow_02 --no-image    # tabular only
  options: --split split11|pooled (default both)  --model logistic|forest|xgboost|cnn (default all + dummy)
           --device cpu|cuda|auto  --validate-only
"""
import argparse
from pathlib import Path

import pandas as pd

from src.data import config, times, validate
from src.models import METHODS
from src.windows import STRATEGIES, Windows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--model", nargs="+", choices=[*METHODS, "dummy"])
    p.add_argument("--split", nargs="+", choices=STRATEGIES)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--no-image", action="store_true", help="tabular only: ignore the config's image block")
    args = p.parse_args()
    base, cfg = config(args.config)
    if args.device:
        cfg["device"] = args.device
    # The image table is read in BOTH modes: --no-image only keeps it out of the model inputs, but its
    # dates still mark the image-window evaluation rows, so the tabular baseline is scored on the same keys.
    image_spec = cfg.pop("image", None) if args.no_image else cfg.get("image")
    args.output.mkdir(parents=True, exist_ok=False)
    frame, severe = validate(base, cfg, args.output / "validation")
    if severe:
        p.exit(2, "Submission validation failed; see validation/validation_report.md\n")
    from src.encoder import image_coverage, read_image
    daily = None
    if image_spec:
        try:
            names, daily = read_image(base, image_spec, cfg["timezone"])
        except (ValueError, OSError) as error:
            p.exit(2, f"Image table could not be read: {error}\n")
        coverage = image_coverage(frame, daily, names)
        pd.DataFrame([coverage]).to_csv(args.output / "validation" / "image_coverage.csv", index=False)
        print(f"image join: {coverage['matched_dong_days']}/{coverage['image_dong_days']} dong-days, "
              f"{coverage['matched_dongs']}/{coverage['image_dongs']} dongs", flush=True)
        if coverage["matched_dong_days"] == 0:
            p.exit(2, "No image row joins the team table on (dong_code, date): image code length "
                      f"{coverage['image_code_lengths']} vs team {coverage['team_code_lengths']}, "
                      f"e.g. {coverage['unmatched_examples']}. See validation/image_coverage.csv\n")
    if args.validate_only:
        return

    import torch
    from src.encoder import image_days_in_window
    from src.plots import plots
    from src.train import run
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable in this PyTorch environment")
    if "available_at" in frame:  # weather published after the observation day is treated as missing
        timely = times(frame.available_at, cfg["timezone"]).lt(frame.date + pd.Timedelta(days=1))
        frame.loc[~timely, list(cfg["features"])] = float("nan")
    image = (names, daily) if (daily is not None and not args.no_image) else None
    windows = Windows(frame, cfg["features"], cfg["days"], cfg["horizon"], image)
    windows.samples["image_days_in_window"] = image_days_in_window(windows.samples, daily, cfg["days"], cfg["horizon"])
    mode = "tabular_image" if image else "tabular"
    methods = args.model or [*METHODS, "dummy"]
    strategies = args.split or list(STRATEGIES)
    summary, pred = run(windows, cfg, args.output / mode, methods, strategies, mode, device)
    plots(args.output / mode, frame, cfg, summary, pred)
    print(summary[["split_strategy", "model_name", "n", "folds", "AUPRC_AP", "AUROC", "recall", "F1"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
