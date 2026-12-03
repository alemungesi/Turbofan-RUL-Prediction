import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import ttest_rel, binomtest



MODELS = ["Linear Regression", "XGBoost", "GRU"]

ALPHA = 0.05
ALPHA_ADJUSTED = ALPHA / 3  # Bonferroni correction for 3 comparisons

def main():
    # Load the results from the repeated experiments
    results_df = pd.read_csv("results/repeated_experiment_results.csv")

    predictions= pd.read_csv("results/repeated_test_engine_predictions.csv")

    #verify the expected number of records
    assert len(results_df) == 30  # 5 runs * 3 models * 2 validation engines
    assert len(predictions) == 500  # 5 runs * 100 test engines

    #verify one prediction record per engine in each run
    assert not predictions.duplicated(["Run", "Engine ID"]).any()

    #verify each engine appear in all 5 runs
    assert predictions.groupby("Engine ID").size().eq(5).all() # Each run should have the same number of test engines

    #Mean and standard deviation
    METRICS = ["MAE", "RMSE", "NASA Score", "Mean NASA Penalty"]

    summary = results_df.groupby(["Dataset", "Model"])[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()

    summary.to_csv("results/repeated_performance_summary.csv", index=False)

    print("\nAverage Performance across all runs:")
    print(summary.round(4).to_string(index=False))



    # Calculater absolute prediction errors
    errors = predictions[["Engine ID"]].copy()

    for model in MODELS:
        errors[model] = abs(predictions[model] - predictions["Actual RUL"])

    #average each engine error across the 5 runs
    engine_errors = errors.groupby("Engine ID")[MODELS].mean()

    assert len(engine_errors) == 100, "There should be 100 unique test engines"

    #statistical si=gnificance testing using paired t-tests

    statistical_results = []

    for model_a, model_b in combinations(MODELS, 2):
        a = engine_errors[model_a]
        b = engine_errors[model_b]

        #paired t-test
        statistic, p_value = ttest_rel(a, b)

        #non-parametric sign test (binomial test)
        differences = a - b

        wins_a = int((differences < 0).sum())
        wins_b = int((differences > 0).sum())

        non_ties = wins_a + wins_b
        sign_p = binomtest(wins_a, non_ties, p=0.5).pvalue if non_ties else 1.0

        statistical_results.append({"Model A": model_a, "Model B": model_b, 
                                    "Paired Observations": len(a), 
                                    "Mean Error Difference": differences.mean(), 
                                    "T Statistic": statistic, 
                                    "T-test p-value": p_value,
                                    "T-test Significant": p_value < ALPHA_ADJUSTED,
                                    "MODEL A Wins": wins_a,
                                    "MODEL B Wins": wins_b,
                                    "Sign test p-value": sign_p,
                                    "Sign Test Significant": sign_p < ALPHA_ADJUSTED})
    statistical_df = pd.DataFrame(statistical_results)
    statistical_df.to_csv("results/repeated_statistical_results.csv", index=False)

    print("\nStatistical Significance Testing:")
    print("Significance threshold:", ALPHA_ADJUSTED)
    print(statistical_df.to_string(index=False))

    #We verify reproduciability for seed 42
    old = pd.read_csv("results/test_engine_predictions.csv")
    old = old[old["Fold"] == 1].sort_values("Engine ID")
    new = predictions[predictions["Run"] == 1].sort_values("Engine ID")

    assert np.array_equal(old["Engine ID"].to_numpy(), 
                            new["Engine ID"].to_numpy()), "Engine IDs are not aligned"

    assert np.array_equal(old["Actual RUL"].to_numpy(),
                            new["Actual RUL"].to_numpy()), "Actual RUL values are not aligned"

    print("\nReproducibility check - Seed 42:")

    for model in MODELS:

        a = old[model].to_numpy()
        b = new[model].to_numpy()

        print(model)
        print("Exact match:", np.array_equal(a, b))
        print("Maximum difference", np.max(np.abs(a - b)))
        print()


if __name__ == "__main__":
    main()