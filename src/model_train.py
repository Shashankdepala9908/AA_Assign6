"""
model_train.py
Builds preprocessing + classification pipeline and trains it.

- Uses ColumnTransformer for numeric preprocessing
- Classifier: XGBoost (or HistGradientBoosting as fallback)
"""
from typing import Tuple
import os

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
import xgboost as xgb
import joblib
import pandas as pd

RANDOM_STATE = 42

def build_pipeline(feature_names) -> Pipeline:
    """
    Build a Pipeline with:
    - SimpleImputer(median)
    - StandardScaler
    - XGBClassifier (or HistGradientBoostingClassifier)

    We treat all columns as numeric (they are encoded numerically).
    """
    # All columns are numeric
    numeric_features = feature_names

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
        ]
    )

    clf = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=RANDOM_STATE,
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=-1,
        verbosity=0,
    )

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("clf", clf),
    ])
    return pipe

def train_pipeline(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2
) -> Tuple[Pipeline, dict]:
    """
    Train the pipeline with a stratified train/test split.

    Returns
    -------
    pipe : Pipeline
        Fitted pipeline.
    splits : dict
        Contains X_train, X_test, y_train, y_test.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    pipe.fit(X_train, y_train)
    splits = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
    return pipe, splits

def save_pipeline(pipe: Pipeline, path: str = "models/pipeline.joblib") -> None:
    """
    Save the trained pipeline to disk.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipe, path)

if __name__ == "__main__":
    from data_load import load_heart

    X, y = load_heart()
    pipe = build_pipeline(feature_names=X.columns.tolist())
    trained_pipe, splits = train_pipeline(pipe, X, y)
    save_pipeline(trained_pipe, "models/pipeline.joblib")
    print("Trained and saved pipeline for heart disease.")
