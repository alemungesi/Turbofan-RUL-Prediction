import shap
import matplotlib.pyplot as plt
from pathlib import Path

from src.data_loader import load_engine_data
from src.preprocessing import add_rul_target

from src.xgboost_model import (
    train_xgboost_model,
    FEATURE_COLUMNS
)


def explain_xgboost(model, data):
    """
    Explain XGBoost predictions using SHAP feature
    importance and feature influence.
    """

    # Extracting input features
    X = data[FEATURE_COLUMNS]

    # Creating SHAP explainer
    explainer = shap.TreeExplainer(model)

    # Calculating SHAP values
    shap_values = explainer(X)

    # 1. Global feature importance plot
    shap.plots.bar(
        shap_values,
        max_display=15,
        show=False
    )

    plt.title("XGBoost SHAP Feature Importance")
    plt.tight_layout()

    plt.savefig(
        "figures/xgboost_shap_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # 2. SHAP beeswarm plot
    shap.plots.beeswarm(
        shap_values,
        max_display=15,
        show=False
    )

    plt.title("XGBoost SHAP Feature Influence")
    plt.tight_layout()

    plt.savefig(
        "figures/xgboost_shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return shap_values


def main():

    # Load development and test datasets
    train_data = load_engine_data(
        "data/raw/train_FD001.txt"
    )

    test_data = load_engine_data(
        "data/raw/test_FD001.txt"
    )

    # Creating RUL targets
    train_data = add_rul_target(train_data)

    # Training final XGBoost model on all development engines
    model = train_xgboost_model(train_data)

    # Selecting the last observed cycle of each test engine
    test_last_rows = (
        test_data
        .sort_values(["engine_id", "cycle"])
        .groupby("engine_id")
        .tail(1)
        .sort_values("engine_id")
    )

    assert len(test_last_rows) == 100

    # Creating figures directory
    Path("figures").mkdir(parents=True, exist_ok=True)

    # Performing SHAP analysis
    explain_xgboost(model, test_last_rows)

    print("\nSHAP analysis completed successfully.")

    print("Figures saved to:")
    print("figures/xgboost_shap_importance.png")
    print("figures/xgboost_shap_beeswarm.png")


if __name__ == "__main__":
    main()