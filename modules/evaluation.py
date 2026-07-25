# modules/evaluation.py
# ─────────────────────────────────────────────────────────────
# Shared, out-of-sample model evaluation (Tasks 1.1–1.3).
#
# One place for cross-validated, imbalance-aware evaluation so the
# RF classifier (Module 1) and the SVM risk model (Module 4) report
# generalization performance the same defensible way — never
# in-sample accuracy as a headline number.
#
# Provides:
#   * a fixed RANDOM_SEED threaded everywhere
#   * adaptive CV: StratifiedKFold(k) with k = min(5, smallest class),
#     falling back to LeaveOneOut when a class has < 2 members
#   * cross_val_predict-based confusion matrix + classification report
#   * imbalance metrics: balanced accuracy, macro-F1, weighted-F1
#   * naive baselines (majority / stratified) evaluated the same way,
#     with lift vs the real model
# ─────────────────────────────────────────────────────────────

import os
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import (
    StratifiedKFold, LeaveOneOut, cross_val_predict, cross_val_score,
)
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix,
)

RANDOM_SEED = 42


def make_cv(y, seed=RANDOM_SEED):
    """Adaptive cross-validation splitter for small, imbalanced data.

    Returns (splitter, name). Uses StratifiedKFold with
    k = min(5, smallest class count); falls back to LeaveOneOut if
    any class has fewer than 2 members (KFold needs >= 2 per class).
    """
    y = np.asarray(y)
    _, counts = np.unique(y, return_counts=True)
    smallest = int(counts.min())
    if smallest < 2:
        return LeaveOneOut(), "LeaveOneOut"
    k = min(5, smallest)
    return (StratifiedKFold(n_splits=k, shuffle=True, random_state=seed),
            f"StratifiedKFold(k={k})")


def evaluate_classifier(estimator, X, y, class_names=None, seed=RANDOM_SEED):
    """Cross-validated, out-of-sample evaluation of `estimator`.

    Returns a dict with cv scheme, mean±std accuracy, balanced accuracy,
    macro/weighted F1, the confusion matrix (+ labels), and the text
    classification report — all from held-out predictions.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    cv, cv_name = make_cv(y, seed)

    # Held-out predictions for confusion matrix / per-class report.
    y_pred = cross_val_predict(clone(estimator), X, y, cv=cv)

    # Per-fold accuracy for mean ± std (LOO folds are size 1, so std is
    # not meaningful there — report pooled accuracy instead).
    if isinstance(cv, LeaveOneOut):
        acc_mean = float(accuracy_score(y, y_pred))
        acc_std = None
    else:
        fold_acc = cross_val_score(clone(estimator), X, y, cv=cv,
                                   scoring="accuracy")
        acc_mean = float(fold_acc.mean())
        acc_std = float(fold_acc.std())

    labels = np.unique(y)
    if class_names is not None:
        target_names = [str(class_names[i]) for i in labels]
    else:
        target_names = [str(l) for l in labels]

    return {
        "cv": cv_name,
        "n_samples": int(len(y)),
        "accuracy_mean": acc_mean,
        "accuracy_std": acc_std,
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "f1_macro": float(f1_score(y, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
        "confusion_labels": target_names,
        "classification_report": classification_report(
            y, y_pred, labels=labels, target_names=target_names,
            zero_division=0),
        "y_true": y.tolist(),
        "y_pred": y_pred.tolist(),
    }


def evaluate_baselines(X, y, seed=RANDOM_SEED):
    """Cross-validated naive baselines evaluated exactly like the real
    model (same CV), so lift is a fair comparison (Task 1.3)."""
    X = np.asarray(X)
    y = np.asarray(y)
    cv, _ = make_cv(y, seed)
    out = {}
    for name, strategy in (("majority_class", "most_frequent"),
                           ("stratified", "stratified")):
        dummy = DummyClassifier(strategy=strategy, random_state=seed)
        pred = cross_val_predict(dummy, X, y, cv=cv)
        out[name] = {
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "f1_macro": float(f1_score(y, pred, average="macro")),
        }
    return out


def lift_over_majority(model_accuracy, baselines):
    """Accuracy lift of the model over the majority-class baseline."""
    return round(model_accuracy - baselines["majority_class"]["accuracy"], 4)


def save_confusion_matrix(cm, labels, path, title):
    """Write a confusion-matrix PNG (used by evaluate.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(1.6 + 0.8 * len(labels),
                                    1.6 + 0.8 * len(labels)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
