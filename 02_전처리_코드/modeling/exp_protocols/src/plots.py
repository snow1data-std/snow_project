import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay


def plots(path, frame, cfg, summary, pred):
    directory = path / "figures"
    directory.mkdir()
    def save(ax, name):
        ax.figure.tight_layout()
        ax.figure.savefig(directory / f"{name}.png", dpi=125)
        plt.close(ax.figure)
    counts = frame.damage_occurrence.value_counts(dropna=False)
    counts.index = ["unknown" if pd.isna(x) else str(int(x)) for x in counts.index]
    save(counts.plot.bar(title="Submitted target class distribution", ylabel="Rows"), "label_distribution")
    save(frame[list(cfg["features"])].isna().mean().plot.bar(title="Weather missing rate", ylim=(0, 1)), "missingness")
    periods = pd.read_csv(path / "split_metadata.csv")
    _, ax = plt.subplots()
    for i, row in periods.iterrows():
        for prefix, color in [("train", "steelblue"), ("test", "crimson")]:
            start, end = pd.to_datetime(row[[prefix + "_start", prefix + "_end"]], utc=True)
            if pd.notna(start):
                ax.plot([start, end], [i, i], lw=3, color=color)
    ax.set(yticks=list(periods.index), yticklabels=periods.split_strategy + ":" + periods.fold.astype(str),
           title="Blue: Train, red: Test")
    save(ax, "split_timeline")
    if pred.empty:
        return
    save(summary.pivot(index="model_name", columns="split_strategy", values="AUPRC_AP")
         .plot.bar(title="Out-of-fold average precision"), "model_comparison")
    folds = pd.read_csv(path / "fold_metrics.csv")
    pooled = folds.loc[folds.split_strategy.eq("pooled") & folds.status.eq("complete")]
    if not pooled.empty:
        save(pooled.pivot(index="fold", columns="model_name", values="AUPRC_AP")
             .plot(marker="o", title="Pooled: per-month average precision"), "fold_metrics_pooled")
    for (strategy, method), group in pred.groupby(["split_strategy", "model_name"]):
        suffix = f"{strategy}_{method}"
        save(ConfusionMatrixDisplay.from_predictions(group.y_true, group.y_pred, labels=[0, 1]).ax_,
             f"confusion_{suffix}")
        if group.y_true.nunique() == 2:
            save(RocCurveDisplay.from_predictions(group.y_true, group.y_probability).ax_, f"roc_{suffix}")
            save(PrecisionRecallDisplay.from_predictions(group.y_true, group.y_probability).ax_, f"pr_{suffix}")
    loss_file = path / "cnn_loss.csv"
    if loss_file.stat().st_size > 2:
        loss = pd.read_csv(loss_file)
        save(loss.pivot(index="epoch", columns=["split_strategy", "fold"], values="train_loss")
             .plot(title="CNN train_loss", legend=False), "train_loss")
