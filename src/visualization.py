import pandas as pd
import matplotlib.pyplot as plt


def plot_model_comparison(summary, dataset, save_path):
    """
    Compare average MAE and RMSE across the three models.
    """

    data = summary[summary["Dataset"] == dataset]

    data = data.set_index("Model").loc[["Linear Regression", "XGBoost", "GRU"]]

    ax = data[["MAE_mean", "RMSE_mean"]].plot(kind="bar",
                                              figsize=(9, 6),
                                              color=["steelblue", "darkorange"],
                                              width=0.65,
                                              rot=0)
    ax.set_title(f"{dataset} Model Performance Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Prediction Error (Cycles)")
    ax.legend(["MAE", "RMSE"])
    ax.grid(axis="y", alpha=0.3)

    # Display numerical values above bars
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def main():

    summary = pd.read_csv("results/model_performance_summary.csv")

    plot_model_comparison(summary,"Validation","figures/validation_model_comparison.png")
    plot_model_comparison(summary,"Test","figures/test_model_comparison.png")

    print("Model comparison plots saved successfully.")

if __name__ == "__main__":
     main()