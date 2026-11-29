import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from itertools import combinations



MODELS = ["Linear Regression", "XGBoost", "GRU"]
ALPHA = 0.05

def summerize_performance(results):
    """
    We calculate mean and std deviation of model performance
    across the five folds
    """

    metrics = ["MAE", "RMSE", "NASA Score", "Mean NASA Penalty"]

    summary =(results.groupby(["Dataset", "Model"])[metrics].agg(["mean", "std"]))

    summary.columns = [f"{metric}_{statistic}"
                       for metric, statistic in summary.columns]

    return summary.reset_index()

def calculate_engine_errors(predictions):
    """
    Calculating absolute prediction errors for each test
    engine and average them across five folds.
    """

    #Verifying expected test prediction records 

    assert len(predictions) == 500
    assert predictions["Engine ID"].nunique() == 100
    assert predictions["Fold"].nunique() == 5

    assert not predictions.duplicated(subset=["Fold", "Engine ID"]).any()

    assert (predictions.groupby("Engine ID")["Fold"].nunique() == 5).all()
    assert (predictions.groupby("Engine ID")["Actual RUL"].nunique() == 1).all()


     #DataFrame for absolute errors

    errors = predictions[["Fold", "Engine ID"]].copy()

    for model in MODELS:
        errors[model] = np.abs(predictions["Actual RUL"] - predictions[model])

    #Averaging each engine's errors across five folds
    engine_errors = (errors.groupby("Engine ID")[MODELS].mean())
    assert len(engine_errors) == 100

    return engine_errors

def perform_paired_tests(engine_errors):
    """
    We perform two sides paired t-tests to compare
    model absolute prediction errors
    """

    results=[]

    for model_a, model_b in combinations(MODELS, 2):

        # Performing paired t-test

        t_statistic, p_value = ttest_rel(engine_errors[model_a],engine_errors[model_b])

        # Calculating mean paired error difference
        mean_difference = (engine_errors[model_a] - engine_errors[model_b]).mean()

        results.append({"Model A": model_a,"Model B": model_b,"Paired Observations": len(engine_errors),
                        "Mean Error Difference": mean_difference,"T Statistic": t_statistic,"P Value": p_value})

    return pd.DataFrame(results)

def main():

    # Loading experimental results
    results = pd.read_csv(
        "results/cross_validation_results.csv"
    )

    predictions = pd.read_csv(
        "results/test_engine_predictions.csv"
    )

    # Averaging model performance across five folds
    summary = summerize_performance(results)

    # Calculating individual engine errors
    engine_errors = calculate_engine_errors(predictions)

    # Performing paired t-tests
    paired_results = perform_paired_tests(engine_errors)

    # Account for the three model comparisons
    paired_results["Significant"] = (
        paired_results["P Value"] < ALPHA / 3
    )

    # we save results
    summary.to_csv(
        "results/model_performance_summary.csv",
        index=False
    )

    paired_results.to_csv(
        "results/paired_ttest_results.csv",
        index=False
    )

    # Displaying results
    print("\nAverage Model Performance")
    print(summary.round(4).to_string(index=False))

    print("\nPaired T-Test Results")
    print(paired_results.to_string(index=False))


if __name__ == "__main__":
    main()