from matplotlib.pylab import seed
import numpy as np
import pandas as pd
from pathlib import Path

from src.data_loader import load_engine_data, load_rul_targets
from src.preprocessing import add_rul_target, split_by_engine

from src.linear_regression_model import train_linear_regression_model, predict_linear_regression
from src.xgboost_model import train_xgboost_model, predict_xgboost
from src.gru_model import fit_gru_scaler, create_gru_sequences, train_gru_model, predict_gru, create_last_sequence_per_engine

from src.evaluation import evaluate_model, clip_rul_predictions

RANDOM_SEEDS = [42, 100, 200, 300, 400]

def create_engine_runs(data):
    """
    craete a five reproducible engine-wise experiments
    each run contains 80 training engines and 20 validation engines
    """
    for run, seed in enumerate(RANDOM_SEEDS, start=1):
        train_data, val_data = split_by_engine(data, test_size=0.2, random_state=seed)

        train_engines = train_data["engine_id"].unique()
        val_engines = val_data["engine_id"].unique()

        #We verify the expected number of engines 
        assert len(train_engines) == 80
        assert len(val_engines) == 20

        #We verify no engines appear in both datasets(no leakage)
        assert len(np.intersect1d(train_engines, val_engines)) == 0, "Engine data leakage detected"

        yield run, seed, train_data, val_data


def run_experiment(run, seed, train_data, val_data, test_data, test_rul_targets):
    """
    We train and evaluate all the 3 models for one reproducible experiment.
    """

    #---------------------------------------------------------------------------------
    #1. Training Linear Reegression 
    #---------------------------------------------------------------------------------

    linear_model = train_linear_regression_model(train_data)

    #---------------------------------------------------------------------------------
    #2. Training XGBoost
    #---------------------------------------------------------------------------------

    xgboost_model = train_xgboost_model(train_data, random_state=seed)

    #---------------------------------------------------------------------------------
    #3. Prepairing GRU sequence
    #---------------------------------------------------------------------------------

    gru_scaler = fit_gru_scaler(train_data)
    X_train_gru, y_train_gru, _ = create_gru_sequences(train_data,gru_scaler)
    X_val_gru, y_val_gru, val_indices = create_gru_sequences(val_data, gru_scaler)

    #---------------------------------------------------------------------------------
    #4. Training GRU
    #---------------------------------------------------------------------------------

    gru_model, gru_history = train_gru_model(X_train_gru, y_train_gru, X_val_gru, y_val_gru,
                                             epochs=50, batch_size=64, random_state=seed
                                             )

    #---------------------------------------------------------------------------------
    #5.FAre Validation predictions
    #---------------------------------------------------------------------------------

    common_val_data = val_data.loc[val_indices]

    assert np.array_equal(common_val_data["RUL"].to_numpy(),y_val_gru), "Validation targets are not aligned"

    linear_val_predictions = clip_rul_predictions(predict_linear_regression(linear_model,common_val_data))
    xgboost_val_predictions = clip_rul_predictions(predict_xgboost(xgboost_model,common_val_data))
    gru_val_predictions = clip_rul_predictions(predict_gru(gru_model, X_val_gru))

    #---------------------------------------------------------------------------------
    #6. Preparering official NASA test data
    #---------------------------------------------------------------------------------

    test_last_rows = (test_data.sort_values(["engine_id", "cycle"])
                      .groupby("engine_id")
                      .tail(1)
                      .sort_values("engine_id"))

    X_test_gru, test_engine_ids = (
        create_last_sequence_per_engine(test_data, gru_scaler))


    # we verify all 100 test engines are included
    assert len(test_last_rows) == 100
    assert len(X_test_gru) == 100

    assert np.array_equal(test_last_rows["engine_id"].to_numpy(),test_engine_ids), "Test engine IDs are not aligned"

    # we align the actual NASA RUL targets
    y_test = (test_rul_targets.set_index("engine_id").loc[test_engine_ids, "RUL"].to_numpy())

    #---------------------------------------------------------------------------------
    # 7. Official test predictions
    #---------------------------------------------------------------------------------

    linear_test_predictions = clip_rul_predictions(predict_linear_regression(linear_model,test_last_rows))
    xgboost_test_predictions = clip_rul_predictions(predict_xgboost(xgboost_model, test_last_rows))
    gru_test_predictions = clip_rul_predictions(predict_gru(gru_model, X_test_gru))

    #---------------------------------------------------------------------------------
    #8. Collect evaluation results
    #---------------------------------------------------------------------------------
    run_results = []

    for model_name, val_pred, test_pred in [
        (
        "Linear Regression", linear_val_predictions, linear_test_predictions
        ),
        ("XGBoost",xgboost_val_predictions,xgboost_test_predictions),
        ("GRU",gru_val_predictions,gru_test_predictions)
    ]:
        for dataset, actual, predicted in [("Validation", y_val_gru, val_pred),
                                           ("Test", y_test, test_pred)]:
            metrics = evaluate_model(actual,predicted)

            run_results.append({"Run": run,"Seed": seed,"Model": model_name,"Dataset": dataset,"Observations": len(actual),
                                 "MAE": metrics["MAE"],"RMSE": metrics["RMSE"],"NASA Score": metrics["NASA Score"],
                                 "Mean NASA Penalty": (metrics["NASA Score"] / len(actual))
            })
    #---------------------------------------------------------------------------------
    # 9. Saving individual test engine predictions
    #---------------------------------------------------------------------------------

    test_predictions = pd.DataFrame({"Run": run,"Seed": seed,"Engine ID": test_engine_ids,"Actual RUL": y_test,
                                     "Linear Regression": linear_test_predictions,"XGBoost": xgboost_test_predictions,
                                     "GRU": gru_test_predictions
    })
    return run_results, test_predictions



def main():
    """
    Execute five reproducible engine-wise experiments, and inddependent
    NASA test-set evaluation
    """

    # Loading the development and official test datasets
    data = load_engine_data("data/raw/train_FD001.txt")
    test_data = load_engine_data("data/raw/test_FD001.txt")
    test_rul_targets = load_rul_targets("data/raw/RUL_FD001.txt")

    # Creating RUL targets for the development dataset
    data = add_rul_target(data)

    # Creating results directory if it does not exist
    Path("results").mkdir(parents=True, exist_ok=True)

    # Storering experimental results
    all_results = []
    all_test_predictions = []

    # Executing all five runs
    for run, seed, train_data, val_data in create_engine_runs(data):

        print("\n" + "=" * 65)
        print(f"run {run}/{len(RANDOM_SEEDS)} | Random Seed: {seed}")
        print("=" * 65)

        print("Training engines:",train_data["engine_id"].nunique())
        print("Validation engines:",val_data["engine_id"].nunique())

        print("Training rows:", len(train_data))
        print("Validation rows:", len(val_data))

        # Training and evaluate all three models
        run_results, test_predictions = run_experiment(
            run,
            seed,
            train_data,
            val_data,
            test_data,
            test_rul_targets
        )

        # Collecting experiment results
        all_results.extend(run_results)
        all_test_predictions.append(test_predictions)

        # Display results for the current run
        print(f"\nRun {run} Results")

        print(
            pd.DataFrame(run_results)
            .round(2)
            .to_string(index=False)
        )

    # combining reulsts from all five runs
    results_df = pd.DataFrame(all_results)
    
    predictions_df = pd.concat(
        all_test_predictions,
        ignore_index=True
        )

    # Verifying expected number of records
    assert len(results_df) == len(RANDOM_SEEDS) * 3 * 2  # 5 runs * 3 models * 2 datasets
    assert len(predictions_df) == len(RANDOM_SEEDS) * 100  # 5 runs * 100 test engines

    # saving the repeated experiment results to CSV files

    results_df.to_csv(
        "results/repeated_experiment_results.csv",
        index=False
    )  

    # Save individual test engine predictions
    predictions_df.to_csv(
        "results/repeated_test_engine_predictions.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("All Five Experiments Completed Successfully")
    print("=" * 65)

    print(results_df.round(2).to_string(index=False))

    print("\nResults saved to:")
    print("results/repeated_experiment_results.csv")
    print("results/repeated_test_engine_predictions.csv")


if __name__ == "__main__":
    main()
    


