import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path




def main ():
    # Loading the performance summary from the repeated experiments
    summary = pd.read_csv("results/repeated_performance_summary.csv")

    #creating figure directory if it does not exist
    Path("figures").mkdir(exist_ok=True)

    #Spearatinng validations and test results
    validation = summary[summary["Dataset"] == "Validation"]
    test = summary[summary["Dataset"] == "Test"]

    #setting model order for consistent plotting
    models = ["Linear Regression", "XGBoost", "GRU"]

    validation = validation.set_index("Model").loc[models]
    test = test.set_index("Model").loc[models]

    #---------------------------------------------------------------------------------
    #1. validation performance 
    #---------------------------------------------------------------------------------

    validation[["MAE_mean", "RMSE_mean"]].plot(kind="bar", 
                yerr=validation[["MAE_std", "RMSE_std"]].to_numpy().T, 
                figsize=(9, 5), capsize=4)

    plt.title("Validation Performance Across 5 Runs")
    plt.ylabel("RUL Error (Cycles)")
    plt.xlabel("Model")
    plt.legend(["MAE", "RMSE"])
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("figures/repeated_validation_comparison.png", dpi=300)
    plt.close()

    #---------------------------------------------------------------------------------
    #2. independent test performance
    #---------------------------------------------------------------------------------
    test[["MAE_mean", "RMSE_mean"]].plot(kind="bar", 
                yerr=test[["MAE_std", "RMSE_std"]].to_numpy().T, 
                figsize=(9, 5), capsize=4)

    plt.title("Independent Test Performance Across 5 Runs")
    plt.ylabel("RUL Error (Cycles)")
    plt.xlabel("Model")
    plt.legend(["MAE", "RMSE"])
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("figures/repeated_test_comparison.png", dpi=300)
    plt.close()

    #---------------------------------------------------------------------------------
    #3. NASA Test Score comparison
    #---------------------------------------------------------------------------------

    plt.figure(figsize=(9, 5))
    plt.bar(models, test["NASA Score_mean"], yerr=test["NASA Score_std"],
            capsize=4)
    plt.title("NASA Test Score Across 5 Runs")
    plt.ylabel("NASA Score")
    plt.xlabel("Model")
    plt.tight_layout()
    plt.savefig("figures/repeated_nasa_score_comparison.png", dpi=300)
    plt.close()

    #---------------------------------------------------------------------------------
    #4. Test performance across five runs 
    #---------------------------------------------------------------------------------

    results = pd.read_csv("results/repeated_experiment_results.csv")
    test_results = results[results["Dataset"] == "Test"]

    for metric in ["MAE", "RMSE"]:
        plt.figure(figsize=(9, 5))
        for model in models:
            model_data = test_results[test_results["Model"] == model].sort_values("Run")

            plt.plot(model_data["Run"], model_data[metric], marker="o", label=model)

        plt.title(f"Test {metric} Across 5 Runs")
        plt.ylabel(f"{metric} (Cycles)")
        plt.xlabel("Run")
        plt.xticks(test_results["Run"].unique())
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"figures/repeated_test_{metric.lower()}_across_runs.png", dpi=300)
        plt.close()

    print("All five performance figures saved successfully.")

if __name__ == "__main__":
     main()