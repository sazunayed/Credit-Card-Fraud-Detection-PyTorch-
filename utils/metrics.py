import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, precision_score, confusion_matrix,
)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    num = tp * tn - fp * fn
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = num / max(den, 1e-9)

    return {
        "auc_roc":     float(roc_auc_score(y_true, y_prob)),
        "auc_pr":      float(average_precision_score(y_true, y_prob)),
        "f1":          float(f1_score(y_true, y_pred, zero_division=0)),
        "precision":   float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":      float(sensitivity),
        "specificity": float(specificity),
        "mcc":         float(mcc),
        "accuracy":    float((tp + tn) / max(tp + tn + fp + fn, 1)),
        "threshold":   float(threshold),
    }


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_f1, best_thr = 0.0, 0.5
    for thr in np.linspace(0.01, 0.99, 200):
        f1 = f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return float(best_thr)


def print_metrics(metrics: dict, title: str = "Results"):
    line = "─" * 38
    print(f"\n{line}\n  {title}\n{line}")
    for key in ["auc_roc", "auc_pr", "f1", "precision", "recall",
                "specificity", "mcc", "accuracy", "threshold"]:
        if key in metrics:
            print(f"  {key:<14}: {metrics[key]:.4f}")
    print(line)
