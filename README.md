
# Credit Card Fraud Detection (PyTorch)

A modular deep learning project for detecting credit card fraud using PyTorch. Includes training, evaluation, prediction, and a simple web UI for demo.

## Features
- Clean, modular codebase
- Handles real or synthetic data
- SMOTE for class balancing
- Training, evaluation, and prediction scripts
- Web UI for manual transaction scoring
- Visualizations: ROC, PR, confusion matrix, training curves

## Project Structure

```
Credit-Card-Fraud-Detection/
├── app.py                # Flask web UI
├── config.py             # All settings in one place
├── data/
│   ├── __init__.py
│   ├── creditcard.csv    # Real dataset (downloaded separately)
│   └── dataset.py        # Data loading, SMOTE, DataLoaders
├── model/
│   ├── __init__.py
│   └── network.py        # FraudNet — simple MLP classifier
├── utils/
│   ├── __init__.py
│   ├── trainer.py        # Training loop, early stopping, checkpointing
│   ├── metrics.py        # AUC-ROC, AUC-PR, F1, MCC, threshold optimizer
│   └── plots.py          # Training curves, ROC, PR, confusion matrix
├── train.py              # Run training
├── evaluate.py           # Evaluate saved checkpoint
├── predict.py            # Single-transaction inference demo
├── requirements.txt      # Python dependencies
├── outputs/
│   ├── checkpoints/      # Saved model weights
│   ├── plots/            # PNG figures
│   └── logs/             # Training logs
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```


## How to Run

```bash
# 1. Train the model
python train.py

# 2. Evaluate on test set
python evaluate.py

# 3. Predict (single transaction demo)
python predict.py
```


## Use Real Data

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
place it in the `data/` folder, and set in `config.py`:

```python
DATA_PATH = "data/creditcard.csv"
```


## Configuration

All hyperparameters and paths are set in `config.py`:

```python
HIDDEN_DIMS   = [128, 64, 32]   # network layer sizes
DROPOUT       = 0.3
EPOCHS        = 50
BATCH_SIZE    = 256
LEARNING_RATE = 1e-3
USE_SMOTE     = True
```


## Output Files

| File | Description |
|---|---|
| `outputs/checkpoints/best_model.pt` | Saved model weights |
| `outputs/plots/training_history.png` | Loss / AUC / F1 curves |
| `outputs/plots/roc_pr.png` | ROC and PR curves |
| `outputs/plots/confusion_matrix.png` | Confusion matrix |
| `outputs/plots/score_distribution.png` | Fraud score distribution |
| `outputs/logs/train.log` | Training log |


## Web UI Demo

```bash
pip install flask
python app.py
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.

**Features:**
- Enter all 29 transaction features manually
- Quick-fill buttons: Normal / Suspicious / Random transaction
- Adjustable decision threshold slider
- Live risk level: LOW / MEDIUM / HIGH / CRITICAL
- Fraud probability bar
- Prediction history log


## output

https://github.com/user-attachments/assets/47cc6d85-af72-45c1-b4ca-5ec4646eb29e


