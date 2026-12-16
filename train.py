import os
import logging
import random
import numpy as np
import torch

import config

os.makedirs(config.LOG_DIR, exist_ok=True)
os.makedirs(config.PLOT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(config.CHECKPOINT_PATH), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{config.LOG_DIR}/train.log", mode="a"),
    ],
)

from data import get_loaders
from model import FraudNet
from utils import train, plot_training


def set_seed(seed: int = config.RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Device: %s", device)

    train_loader, val_loader, _, scaler, pos_weight = get_loaders()

    model = FraudNet().to(device)
    logging.info(
        "Model: %s | Params: %s",
        model.__class__.__name__,
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
    )

    history = train(model, train_loader, val_loader, pos_weight)
    plot_training(history)
    logging.info("Done. Run: python evaluate.py")


if __name__ == "__main__":
    main()
