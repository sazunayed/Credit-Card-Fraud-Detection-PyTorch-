import logging
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config

logger = logging.getLogger(__name__)


class FraudDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        import torch
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_data():
    if config.DATA_PATH:
        import pandas as pd
        df = pd.read_csv(config.DATA_PATH)
        feature_cols = [c for c in df.columns if c != "Class"]
        X = df[feature_cols].values.astype(np.float32)
        y = df["Class"].values.astype(np.int64)
        logger.info("Loaded %s — %d rows, %d features", config.DATA_PATH, len(y), X.shape[1])
    else:
        logger.info("No CSV found — generating synthetic data.")
        rng = np.random.default_rng(config.RANDOM_SEED)
        n_legit, n_fraud = 9800, 200
        X = np.vstack([
            rng.normal(0.0, 1.0, (n_legit, config.N_FEATURES)).astype(np.float32),
            rng.normal(2.0, 1.5, (n_fraud, config.N_FEATURES)).astype(np.float32),
        ])
        y = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)]).astype(np.int64)
        logger.info("Synthetic: %d legitimate + %d fraud", n_legit, n_fraud)

    return X, y


def get_loaders():
    X, y = load_data()

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        stratify=y, random_state=config.RANDOM_SEED,
    )
    val_frac = config.VAL_SIZE / (1 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_frac,
        stratify=y_tv, random_state=config.RANDOM_SEED,
    )
    logger.info("Split — train: %d | val: %d | test: %d", len(y_train), len(y_val), len(y_test))

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    pos_weight = float(n_neg / max(n_pos, 1))
    logger.info("Class weight (pos_weight): %.1f", pos_weight)

    if config.USE_SMOTE:
        try:
            from imblearn.over_sampling import SMOTE
            X_train, y_train = SMOTE(random_state=config.RANDOM_SEED).fit_resample(X_train, y_train)
            logger.info("SMOTE applied — train now: %d samples", len(y_train))
        except ImportError:
            logger.warning("imbalanced-learn not installed — skipping SMOTE.")

    train_loader = DataLoader(FraudDataset(X_train, y_train), batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(FraudDataset(X_val,   y_val),   batch_size=config.BATCH_SIZE * 2)
    test_loader  = DataLoader(FraudDataset(X_test,  y_test),  batch_size=config.BATCH_SIZE * 2)

    return train_loader, val_loader, test_loader, scaler, pos_weight
