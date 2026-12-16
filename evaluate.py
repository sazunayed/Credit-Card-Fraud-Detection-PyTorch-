import logging
import numpy as np
import torch

import config
from data import get_loaders
from model import FraudNet
from utils import (
    compute_metrics, find_best_threshold, print_metrics,
    plot_roc_pr, plot_confusion_matrix, plot_score_distribution,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader, _, _ = get_loaders()

    model = FraudNet().to(device)
    model.load_state_dict(torch.load(config.CHECKPOINT_PATH, map_location=device))
    model.eval()
    logging.info("Loaded checkpoint: %s", config.CHECKPOINT_PATH)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in test_loader:
            probs = torch.sigmoid(model(X.to(device))).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)

    threshold = find_best_threshold(y_true, y_prob)
    metrics   = compute_metrics(y_true, y_prob, threshold=threshold)
    print_metrics(metrics, title="Test Set Results")

    print("\nSaving plots ...")
    plot_roc_pr(y_true, y_prob)
    plot_confusion_matrix(y_true, y_prob, threshold)
    plot_score_distribution(y_true, y_prob, threshold)
    logging.info("All plots saved to %s/", config.PLOT_DIR)


if __name__ == "__main__":
    main()
