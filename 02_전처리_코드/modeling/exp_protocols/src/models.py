"""Tabular classifiers (LR / RF / XGBoost) and the scores used for every model."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METHODS = ("logistic", "forest", "xgboost", "cnn")


def classifier(method, seed, y, n_jobs=-1):
    if method == "dummy":
        return DummyClassifier(strategy="prior")
    if len(np.unique(y)) != 2:
        raise ValueError("Training fold must contain both classes")
    if method == "logistic":
        model = LogisticRegression(class_weight="balanced", random_state=seed, max_iter=300)
        return make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True),
                             StandardScaler(), model)
    if method == "forest":
        model = RandomForestClassifier(n_estimators=40, max_depth=8, n_jobs=n_jobs,
                                       class_weight="balanced", random_state=seed)
    elif method == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=40, max_depth=4, tree_method="hist", n_jobs=n_jobs,
                              scale_pos_weight=float((y == 0).sum() / (y == 1).sum()), random_state=seed)
    else:
        raise ValueError(f"Unknown tabular method {method}")
    return make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True), model)


def tab_fit(method, x, names, xt, y, cfg):
    """x / xt: the fold's train / test matrices (built once per fold and shared by every tabular model)."""
    model = classifier(method, cfg["seed"], y, cfg.get("n_jobs", -1))
    model.fit(x, y)
    probability = model.predict_proba(xt)[:, 1]
    importance = []
    if method in {"forest", "xgboost"}:
        imputer, estimator = [item for _, item in model.steps]
        importance = list(zip(imputer.get_feature_names_out(names), estimator.feature_importances_))
    return probability, model, names, importance


def metrics(actual, probability, prediction):
    """AP (AUPRC, main score), AUROC, and thresholded scores of the 0/1 prediction."""
    y = np.asarray(actual, dtype=int)
    scores = np.asarray(probability, dtype=float)
    pred = np.asarray(prediction, dtype=int)
    if len(y) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid probability scores")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    divide = lambda a, b: float(a / b) if b else float("nan")
    both = tp + fn and tn + fp
    result = {"AUPRC_AP": float(average_precision_score(y, scores)) if tp + fn else float("nan"),
              "AUROC": float(roc_auc_score(y, scores)) if both else float("nan"),
              "precision": divide(tp, tp + fp), "recall": divide(tp, tp + fn),
              "F1": divide(2 * tp, 2 * tp + fp + fn) if tp + fn else float("nan"),
              "accuracy": divide(tp + tn, len(y)), "specificity": divide(tn, tn + fp),
              "balanced_accuracy": (divide(tp, tp + fn) + divide(tn, tn + fp)) / 2,
              "TN": tn, "FP": fp, "FN": fn, "TP": tp}
    result["false_negative_rate"] = 1 - result["recall"]
    if both:
        p, r, _ = precision_recall_curve(y, scores)
        result["PR_AUC_TRAPEZOID"] = auc(r, p)
    else:
        result["PR_AUC_TRAPEZOID"] = float("nan")
    return result
