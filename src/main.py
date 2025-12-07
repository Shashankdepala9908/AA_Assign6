"""
main.py
Entry point:
1. Load heart disease data
2. Build and train pipeline
3. Evaluate metrics
4. Run interpretability suite:
   - permutation importance
   - PDP + ICE for key features
5. Save artifacts and print short console summary
"""
import os

from data_load import load_heart
from model_train import build_pipeline, train_pipeline, save_pipeline
from evaluate import compute_metrics, save_metrics
from interpret import permutation_importance_plot, pdp_ice_plot

# Clinically meaningful features for PDP/ICE:
# - age: risk tends to increase with age
# - trestbps: resting blood pressure
# - oldpeak: ST depression induced by exercise
PDP_FEATURES = ["age", "trestbps", "oldpeak"]


def main():
    # Ensure output folders exist
    os.makedirs("figures", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # 1. Load data
    X, y = load_heart("data/raw/heart.csv")
    print(f"Loaded heart dataset: {X.shape[0]} rows x {X.shape[1]} features")
    print("Features:", list(X.columns))

    # 2. Build and train model
    pipe = build_pipeline(feature_names=X.columns.tolist())
    trained_pipe, splits = train_pipeline(pipe, X, y, test_size=0.2)
    save_pipeline(trained_pipe, "models/pipeline.joblib")
    print("Model trained and saved to models/pipeline.joblib")

    # 3. Evaluate performance on test set
    metrics = compute_metrics(trained_pipe, splits["X_test"], splits["y_test"])
    save_metrics(metrics, "figures/metrics.json")
    print("Test metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")

    # 4. Permutation importance on test set
    perm_info = permutation_importance_plot(
        trained_pipe,
        splits["X_test"],
        splits["y_test"],
        outpath="figures/permutation_importance.png",
    )
    print("Saved permutation importance plot -> figures/permutation_importance.png")
    print("Top 5 important features (permutation):")
    for name, val in list(zip(perm_info["feature_names"], perm_info["importances"]))[:5]:
        print(f"  {name}: {val:.4f}")

    # 5. PDP + ICE for key clinical features
    # Make sure the selected features exist in the dataset
    used_pdp_features = [f for f in PDP_FEATURES if f in X.columns]
    if not used_pdp_features:
        print("Warning: none of PDP_FEATURES found in columns; skipping PDP/ICE.")
    else:
        pdp_ice_plot(
            trained_pipe,
            splits["X_test"],
            used_pdp_features,
            outpath="figures/pdp_ice.png",
            kind="both",
        )
        print("Saved PDP + ICE plot -> figures/pdp_ice.png")


if __name__ == "__main__":
    main()
