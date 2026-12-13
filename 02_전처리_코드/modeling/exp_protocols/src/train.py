"""Fold loop: per fold, pretrain + freeze the shared encoder on the train rows, then fit and score each model."""
import hashlib
import json
import platform
from importlib import metadata

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from src import cnn, encoder
from src.models import metrics, tab_fit
from src.windows import split_plan


def periods(samples, indices, prefix):
    selected = samples.iloc[indices]
    dates = selected.sample_date
    return {f"{prefix}_start": dates.min(), f"{prefix}_end": dates.max(), f"{prefix}_rows": len(selected),
            f"{prefix}_positive": int(selected.damage_occurrence.eq(1).sum()),
            f"{prefix}_negative": int(selected.damage_occurrence.eq(0).sum()),
            # windows holding >= 1 image day (same in tabular and tabular_image runs)
            f"{prefix}_image_windows": int(selected.image_days_in_window.gt(0).sum()) if "image_days_in_window" in selected else 0,
            f"{prefix}_image_window_positive": int((selected.image_days_in_window.gt(0)
                                                    & selected.damage_occurrence.eq(1)).sum())
            if "image_days_in_window" in selected else 0}


def check_encoder(path, windows, data, device, n=4096):
    """Round-trip: the saved encoder reloads with weights_only=True and reproduces the fold's day vectors."""
    weather, image, _, n_weather, order = encoder.load(path, device)
    if order != list(windows.channels):
        raise ValueError("Encoder input schema mismatch")
    has_image = np.flatnonzero(np.isfinite(windows.flat[:, n_weather:]).any(1)) if image else np.array([], int)
    rows = np.unique(np.r_[np.arange(min(n, len(windows.flat))), has_image[:n]]).astype(int)
    again = encoder.encode_rows(windows.flat[rows], n_weather, weather, image, device)
    np.testing.assert_allclose(again, data.flat[rows], atol=1e-5)


def run(windows, cfg, output, methods, strategies, mode, device):
    n_weather = len(cfg["features"])
    output.mkdir(parents=True, exist_ok=False)
    ckpt = output / "checkpoints"
    ckpt.mkdir()
    predictions, records, split_rows, importance, loss_rows, encoder_rows = [], [], [], [], [], []
    samples = windows.samples
    target = samples.damage_occurrence.to_numpy(dtype=float)
    threshold = cfg["threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold is out of range")
    config_out = {**cfg, "input_mode": mode, "effective_device": device, "feature_order": windows.channels,
                  "shared_encoder": encoder.settings(cfg), "python": platform.python_version(),
                  "versions": {x: metadata.version(x) for x in ["pandas", "numpy", "scikit-learn", "torch", "pyarrow"]}}
    (output / "model_config.yaml").write_text(yaml.safe_dump(config_out, allow_unicode=True), encoding="utf-8")
    anchor = None
    for strategy in strategies:
        plan = split_plan(samples, strategy, cfg)
        eligible = set(np.concatenate([f.test for f in plan]))
        if sum(len(f.test) for f in plan) != len(eligible) or (anchor is not None and eligible != anchor):
            raise RuntimeError("Evaluation rows differ between protocols or overlap across folds")
        anchor = eligible
        for fold in plan:
            tr, te = fold.train, fold.test
            row = dict(split_strategy=strategy, fold=fold.number, **periods(samples, tr, "train"),
                       **periods(samples, te, "test"), test_calendar_start=fold.test_start,
                       test_calendar_end=fold.test_end, excluded_lookback=windows.excluded_lookback)
            split_rows.append(row)
            data, enc_state, enc_history = encoder.wrap(windows, n_weather, tr, cfg, device)
            enc_path = ckpt / f"{strategy}_{fold.number:03}_encoder.pt"
            torch.save(enc_state, enc_path)
            check_encoder(enc_path, windows, data, device)
            encoder_rows.extend(dict(disaster=cfg["disaster"], split_strategy=strategy, fold=fold.number, **r)
                                for r in enc_history)
            matrices = None
            for method in methods:
                key = dict(disaster=cfg["disaster"], model_name=method, split_strategy=strategy, fold=fold.number)
                if len(np.unique(target[tr])) < 2 or not len(te):
                    records.append(dict(key, status="single_class_train" if len(np.unique(target[tr])) < 2 else "empty_test"))
                    continue
                print(f"{cfg['disaster']} {mode} {strategy} fold {fold.number} {method}", flush=True)
                if method == "cnn":
                    p, state, history, loader = cnn.fit(data, tr, te, target, cfg["cnn"], cfg["seed"], device)
                    names, imp = data.channels, []
                    loss_rows.extend(dict(key, **r) for r in history)
                else:
                    if matrices is None:
                        x, names = data.tabular(tr, cfg["representation"])
                        matrices = (x, names, data.tabular(te, cfg["representation"])[0])
                    p, state, names, imp = tab_fit(method, matrices[0], matrices[1], matrices[2], target[tr], cfg)
                actual = target[te].astype(int)
                pred = (p >= threshold).astype(int)
                score = metrics(actual, p, pred)
                records.append(dict(key, threshold=threshold, status="complete", **score))
                keep = [col for col in ["sample_id", "sample_date", "dong_code", "event_id", "damage_flag",
                                        "casualties", "property_damage_krw", "burned_area_ha", "image_days_in_window"]
                        if col in samples]
                selected = samples.iloc[te][keep].rename(columns={"sample_date": "date"}).copy()
                selected = selected.assign(**key, threshold=threshold, y_true=actual, y_pred=pred,
                                           y_probability=p, error_type=np.select(
                                               [(actual == 1) & (pred == 1), (actual == 0) & (pred == 0),
                                                (actual == 0) & (pred == 1)], ["TP", "TN", "FP"], default="FN"))
                predictions.append(selected)
                prefix = ckpt / f"{strategy}_{fold.number:03}_{method}"
                state_meta = json.loads(json.dumps(dict(key, names=names, config=config_out,
                                                      split=row, score=score, threshold=threshold), default=str))
                if method == "cnn":
                    path = prefix.with_suffix(".pt")
                    torch.save(dict(state, metadata=state_meta), path)
                    restored = torch.load(path, map_location=device, weights_only=True)  # round-trip check
                    if restored["metadata"]["names"] != data.channels:
                        raise ValueError("CNN input schema mismatch")
                    loaded = cnn.network(len(data.channels), restored["cnn"]).to(device)
                    loaded.load_state_dict(restored["model"])
                    np.testing.assert_allclose(cnn.predict(loaded, loader, restored["mean"], restored["scale"], device),
                                               p, atol=1e-6)
                else:
                    joblib.dump(state, prefix.with_suffix(".joblib"))
                prefix.with_suffix(".yaml").write_text(yaml.safe_dump(state_meta, allow_unicode=True), encoding="utf-8")
                importance.extend(dict(key, feature=name, importance=float(value)) for name, value in imp)
    fold_metrics = pd.DataFrame(records)
    pred = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(
        columns=["error_type", "split_strategy", "model_name", "sample_id"])
    summaries = []
    stat = ["precision", "recall", "F1", "AUROC", "AUPRC_AP", "false_negative_rate"]
    for (strategy, method), p in pred.groupby(["split_strategy", "model_name"]):
        if p.sample_id.duplicated().any():
            raise RuntimeError("Repeated out-of-fold predictions")
        score = metrics(p.y_true, p.y_probability, p.y_pred)  # pooled over every fold
        scores = fold_metrics.loc[fold_metrics.split_strategy.eq(strategy) & fold_metrics.model_name.eq(method)]
        summaries.append(dict(disaster=cfg["disaster"], split_strategy=strategy, model_name=method,
                              input_mode=mode, n=len(p), folds=len(scores), **score,
                              **{f"fold_mean_{s}": scores[s].mean() for s in stat},
                              **{f"fold_sd_{s}": scores[s].std() for s in stat}))
    summary = pd.DataFrame(summaries)
    if "image_days_in_window" in pred and pred.image_days_in_window.gt(0).any():
        rows = []
        for (strategy, method), p in pred.loc[pred.image_days_in_window.gt(0)].groupby(["split_strategy", "model_name"]):
            keys_sha = hashlib.sha256("\n".join(sorted(p.sample_id.astype(str))).encode()).hexdigest()[:16]
            rows.append(dict(disaster=cfg["disaster"], split_strategy=strategy, model_name=method, input_mode=mode,
                             n=len(p), positives=int(p.y_true.sum()), keys_sha=keys_sha,
                             **metrics(p.y_true, p.y_probability, p.y_pred)))
        pd.DataFrame(rows).to_csv(output / "metrics_image_window.csv", index=False)
    pred.to_parquet(output / "predictions.parquet", index=False)
    for name, table in [("fold_metrics", fold_metrics), ("metrics", summary),
                        ("false_negatives", pred.loc[pred.error_type.eq("FN")]),
                        ("split_metadata", pd.DataFrame(split_rows)), ("feature_importance", pd.DataFrame(importance)),
                        ("cnn_loss", pd.DataFrame(loss_rows)), ("encoder_loss", pd.DataFrame(encoder_rows))]:
        table.to_csv(output / f"{name}.csv", index=False)
    return summary, pred
