"""
interpret.py
Interpretability utilities:
- Permutation importance on held-out test data
- Partial Dependence + ICE plots for key features

Figures are saved under figures/.
"""
import os
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance, PartialDependenceDisplay


def permutation_importance_plot(
    pipe,
    X_test: pd.DataFrame,
    y_test,
    n_repeats: int = 20,
    random_state: int = 42,
    outpath: str = "figures/permutation_importance.png",
) -> Dict[str, list]:
    """
    Compute permutation importance on held-out test data and save a bar chart.

    Returns a dict with sorted feature_names and importance values (for reporting).
    """
    r = permutation_importance(
        pipe,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    importances_mean = r.importances_mean
    importances_std = r.importances_std
    feature_names = X_test.columns.to_list()

    # Sort by mean importance
    idx = np.argsort(importances_mean)[::-1]
    sorted_names = [feature_names[i] for i in idx]
    sorted_vals = importances_mean[idx]
    sorted_errs = importances_std[idx]

    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.figure(figsize=(8, 6))
    # horizontal bar plot (most important at top)
    positions = np.arange(len(sorted_vals))
    plt.barh(positions, sorted_vals, xerr=sorted_errs, align="center")
    plt.yticks(positions, sorted_names)
    plt.gca().invert_yaxis()
    plt.xlabel("Permutation importance (mean decrease in score)")
    plt.title("Permutation Importance (Test Set)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

    return {
        "feature_names": sorted_names,
        "importances": sorted_vals.tolist(),
    }


def pdp_ice_plot(
    pipe,
    X: pd.DataFrame,
    features: List[str],
    outpath: str = "figures/pdp_ice.png",
    kind: str = "both",
    grid_resolution: int = 100,
) -> None:
    """
    Create PDP + ICE plots for selected features and save the figure.

    Parameters
    ----------
    pipe : fitted sklearn Pipeline
    X : pd.DataFrame
        Data to use for PDP/ICE computation (e.g., test set).
    features : list of str
        Column names to plot.
    kind : {'average', 'individual', 'both'}
        'both' = PDP + ICE overlay.
    """
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    n_feats = len(features)
    fig, axes = plt.subplots(n_feats, 1, figsize=(7, 4 * n_feats))

    if n_feats == 1:
        axes = [axes]

    for ax, feat in zip(axes, features):
        PartialDependenceDisplay.from_estimator(
            pipe,
            X,
            [feat],
            kind=kind,
            grid_resolution=grid_resolution,
            ax=ax,
        )
        ax.set_title(f"PDP and ICE for {feat}")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()
