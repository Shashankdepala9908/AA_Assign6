

## `src/data_load.py`

"""
data_load.py
Load the Kaggle Heart Disease dataset and return features (X) and target (y).

Expected file: data/raw/heart.csv
Expected columns (typical):
    age, sex, cp, trestbps, chol, fbs, restecg,
    thalach, exang, oldpeak, slope, ca, thal, target
"""
import pandas as pd
from typing import Tuple

def load_heart(path: str = "data/raw/heart.csv") -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load the Heart Disease dataset and return (X, y).

    Parameters
    ----------
    path : str
        Path to the CSV.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (all columns except 'target').
    y : pd.Series
        Binary target (1 = heart disease, 0 = no disease).
    """
    df = pd.read_csv(path)
    if "target" not in df.columns:
        raise ValueError("Expected a 'target' column in heart.csv.")
    X = df.drop(columns=["target"])
    y = df["target"]
    return X, y

if __name__ == "__main__":
    X, y = load_heart()
    print("Loaded heart dataset:", X.shape, "features:", list(X.columns))
