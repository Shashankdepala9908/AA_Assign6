"""
evaluate.py
Model evaluation utilities for the heart disease classifier.
"""
import json
import os
from typing import Dict

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

def compute_metrics(pipe, X_test, y_test) -> Dict[str, float]:
    """
    Compute accuracy, precision, recall, F1, and ROC-AUC.

    We use predicted probabilities from pipe.predict_proba.
    """
    proba = pipe.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    return metrics

def save_metrics(metrics: Dict[str, float], path: str = "figures/metrics.json") -> None:
    """
    Save metrics as JSON (for easy copy into PPT or report).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    # Just a placeholder smoke test; real use is from main.py
    print("evaluate.py ready.")
