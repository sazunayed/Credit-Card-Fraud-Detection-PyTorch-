import os
import logging
import numpy as np
import torch
import torch.nn as nn

import config
from utils.metrics import compute_metrics

logger = logging.getLogger(__name__)


class EarlyStopping:
    def __init__(self, patience: int = config.PATIENCE):
        self.patience     = patience
        self.best         = -np.inf
        self.counter      = 0
        self.best_weights = None

    def step(self, val_score: float, model: nn.Module) -> bool:
        if val_score > self.best + 1e-4:
            self.best         = val_score
            self.counter      = 0
            self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore(self, model: nn.Module):
        if self.best_weights:
            model.load_state_dict({
                k: v.to(next(model.parameters()).device)
                for k, v in self.best_weights.items()
            })
            logger.info("Best weights restored (val AUC-PR = %.4f)", self.best)


def train(model, train_loader, val_loader, pos_weight: float) -> dict:
    device = next(model.parameters()).device

    criterion  = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer  = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)
    early_stop = EarlyStopping(patience=config.PATIENCE)

    history = {"train_loss": [], "val_auc_roc": [], "val_auc_pr": [], "val_f1": []}

    os.makedirs(os.path.dirname(config.CHECKPOINT_PATH), exist_ok=True)
    logger.info("Training for up to %d epochs ...", config.EPOCHS)

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(y)

        train_loss = total_loss / len(train_loader.dataset)

        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for X, y in val_loader:
                probs = torch.sigmoid(model(X.to(device))).cpu().numpy()
                all_probs.append(probs)
                all_labels.append(y.numpy())

        y_prob  = np.concatenate(all_probs)
        y_true  = np.concatenate(all_labels)
        metrics = compute_metrics(y_true, y_prob)

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_auc_roc"].append(metrics["auc_roc"])
        history["val_auc_pr"].append(metrics["auc_pr"])
        history["val_f1"].append(metrics["f1"])

        logger.info(
            "Epoch %3d/%d | loss=%.4f | AUC-ROC=%.4f | AUC-PR=%.4f | F1=%.4f",
            epoch, config.EPOCHS, train_loss,
            metrics["auc_roc"], metrics["auc_pr"], metrics["f1"],
        )

        if early_stop.step(metrics["auc_pr"], model):
            logger.info("Early stopping at epoch %d.", epoch)
            break

    early_stop.restore(model)
    torch.save(model.state_dict(), config.CHECKPOINT_PATH)
    logger.info("Checkpoint saved → %s", config.CHECKPOINT_PATH)

    return history
