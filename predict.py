import numpy as np
import torch

import config
from model import FraudNet
from data import get_loaders


def predict(features: np.ndarray, scaler, model, threshold: float = 0.5) -> dict:
    model.eval()
    X = scaler.transform(features.reshape(1, -1))
    X = torch.tensor(X, dtype=torch.float32)

    with torch.no_grad():
        prob = torch.sigmoid(model(X)).item()

    if prob >= 0.85:
        risk = "CRITICAL"
    elif prob >= threshold:
        risk = "HIGH"
    elif prob >= threshold * 0.5:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "fraud_probability": round(prob, 4),
        "is_fraud":          prob >= threshold,
        "risk_level":        risk,
    }


def main():
    _, _, test_loader, scaler, _ = get_loaders()
    model = FraudNet()
    model.load_state_dict(torch.load(config.CHECKPOINT_PATH, map_location="cpu"))

    X_batch, y_batch = next(iter(test_loader))
    print("\n  INFERENCE DEMO — 5 Transactions")
    print("  " + "=" * 55)

    for i in range(5):
        raw    = scaler.inverse_transform(X_batch[i].numpy().reshape(1, -1))[0]
        result = predict(raw, scaler, model)
        actual = "FRAUD"  if y_batch[i].item() == 1 else "NORMAL"
        pred   = "FRAUD"  if result["is_fraud"]      else "NORMAL"
        match  = "✓" if actual == pred else "✗"
        print(
            f"  {match} Txn {i+1} | Prob: {result['fraud_probability']:.4f} "
            f"| Risk: {result['risk_level']:8s} | Pred: {pred:6s} | Actual: {actual}"
        )

    print("  " + "=" * 55)


if __name__ == "__main__":
    main()
