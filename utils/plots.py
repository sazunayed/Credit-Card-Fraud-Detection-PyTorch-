import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, roc_auc_score, average_precision_score

import config


def _save(fig, name: str):
    os.makedirs(config.PLOT_DIR, exist_ok=True)
    path = os.path.join(config.PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_training(history: dict):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(epochs, history["train_loss"], color="steelblue")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")

    axes[1].plot(epochs, history["val_auc_roc"], color="darkorange")
    axes[1].set_title("Val AUC-ROC")
    axes[1].set_xlabel("Epoch")

    axes[2].plot(epochs, history["val_f1"], color="seagreen")
    axes[2].set_title("Val F1")
    axes[2].set_xlabel("Epoch")

    for ax in axes:
        ax.grid(True, alpha=0.3)

    fig.suptitle("Training History", fontsize=13)
    plt.tight_layout()
    _save(fig, "training_history.png")


def plot_roc_pr(y_true: np.ndarray, y_prob: np.ndarray):
    fpr, tpr, _   = roc_curve(y_true, y_prob)
    prec, rec, _  = precision_recall_curve(y_true, y_prob)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(fpr, tpr, color="steelblue", linewidth=2,
             label=f"AUC = {roc_auc_score(y_true, y_prob):.4f}")
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(rec, prec, color="darkorange", linewidth=2,
             label=f"AUC-PR = {average_precision_score(y_true, y_prob):.4f}")
    ax2.axhline(y=y_true.mean(), color="gray", linestyle=":", label="Baseline")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, "roc_pr.png")


def plot_confusion_matrix(y_true: np.ndarray, y_prob: np.ndarray, threshold: float):
    import seaborn as sns
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Normal", "Fraud"],
                yticklabels=["Normal", "Fraud"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (threshold={threshold:.2f})")
    plt.tight_layout()
    _save(fig, "confusion_matrix.png")


def plot_score_distribution(y_true: np.ndarray, y_prob: np.ndarray, threshold: float):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(y_prob[y_true == 0], bins=80, alpha=0.6, color="steelblue", label="Normal", density=True)
    ax.hist(y_prob[y_true == 1], bins=40, alpha=0.75, color="tomato",   label="Fraud",  density=True)
    ax.axvline(x=threshold, color="black", linewidth=2, linestyle="--",
               label=f"Threshold = {threshold:.2f}")
    ax.set_xlabel("Fraud Probability")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "score_distribution.png")
