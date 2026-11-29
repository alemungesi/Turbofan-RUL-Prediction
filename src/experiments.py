import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import KFold 
from src.data_loader import load_engine_data, load_rul_targets
from src.preprocessing import add_rul_target

from src.linear_regression_model import train_linear_regression_model, predict_linear_regression
from src.xgboost_model import train_xgboost_model, predict_xgboost
from src.gru_model import fit_gru_scaler, create_gru_sequences, train_gru_model, predict_gru, create_last_sequence_per_engine

from src.evaluation import evaluate_model, clip_rul_predictions


N_SPLITS = 5
RANDOM_STATE = 42


def create_engine_folds(data):
    """
    Create five engine-wise CV folds.
    each fold should contain 80 training engines and 
    20 validations ingines
    """

    # Extractin unique engine IDs 
    engine_ids = np.sort(data["engine_id"].unique())

    # Initilizing 5-Fold CV 

    kfold = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    for fold, (train_idx, val_idx) in enumerate(kfold.split(engine_ids), start = 1):

        #We identify training and validation engines
        train_engines = engine_ids[train_idx]
        val_engines = engine_ids[val_idx]

        #We select observation belonh=ging to each engine groups 
        train_data = data[data["engine_id"].isin(train_engines)].copy()
        val_data = data[data["engine_id"].isin(val_engines)].copy()

        #ensure no engines appears in both datasets 
        assert len(np.intersect1d(train_engines, val_engines)) == 0, "Engine data leakage detected"

        yield fold, train_data, val_data

def run_fold_experiment(fold, train_data, val_data, test_data, test_rul_targets):
    """
    We train and evaluate all the 3 models for one CV fold
    """

    #---------------------------------------------------------------------------------
    #1. Training Linear Reegression 
    #---------------------------------------------------------------------------------

    linear_model = train_linear_regression_model(train_data)

    #---------------------------------------------------------------------------------
    #2. Training XGBoost
    #---------------------------------------------------------------------------------

    xgboost_model = train_xgboost_model(train_data)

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
                                             epochs=50, batch_size=64, random_state=RANDOM_STATE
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
    fold_results = []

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
            fold_results.append({"Fold": fold,"Model": model_name,"Dataset": dataset,"Observations": len(actual),
                                 "MAE": metrics["MAE"],"RMSE": metrics["RMSE"],"NASA Score": metrics["NASA Score"],
                                 "Mean NASA Penalty": (metrics["NASA Score"] / len(actual))
            })
    #---------------------------------------------------------------------------------
    # 9. Saving individual test engine predictions
    #---------------------------------------------------------------------------------

    test_predictions = pd.DataFrame({"Fold": fold,"Engine ID": test_engine_ids,"Actual RUL": y_test,
                                     "Linear Regression": linear_test_predictions,"XGBoost": xgboost_test_predictions,
                                     "GRU": gru_test_predictions
    })
    return fold_results, test_predictions



def main():
    """
    Execute five-fold engine-wise cross-validation
    and independent NASA test-set evaluation.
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
    all_validation_engines = []

    # Executing all five folds
    for fold, train_data, val_data in create_engine_folds(data):

        print("\n" + "=" * 65)
        print(f"Fold {fold}/{N_SPLITS}")
        print("=" * 65)

        print(
            "Training engines:",
            train_data["engine_id"].nunique()
        )

        print(
            "Validation engines:",
            val_data["engine_id"].nunique()
        )

        print("Training rows:", len(train_data))
        print("Validation rows:", len(val_data))

        all_validation_engines.extend(
            val_data["engine_id"].unique()
        )

        # Training and evaluate all three models
        fold_results, test_predictions = run_fold_experiment(
            fold,
            train_data,
            val_data,
            test_data,
            test_rul_targets
        )

        # Collecting fold results
        all_results.extend(fold_results)
        all_test_predictions.append(test_predictions)

        # Display results for the current fold
        print(f"\nFold {fold} Results")

        print(
            pd.DataFrame(fold_results)
            .round(2)
            .to_string(index=False)
        )

    # Verifying every engine was validated exactly once
    unique_engines, counts = np.unique(
        all_validation_engines,
        return_counts=True
    )

    assert len(unique_engines) == 100
    assert (counts == 1).all()

    # Combining results from all five folds
    results_df = pd.DataFrame(all_results)

    predictions_df = pd.concat(
        all_test_predictions,
        ignore_index=True
    )

    # Verifying the expected number of records
    assert len(results_df) == 30
    assert len(predictions_df) == 500

    # Saving experimental results
    results_df.to_csv(
        "results/cross_validation_results.csv",
        index=False
    )

    # Save individual test engine predictions
    predictions_df.to_csv(
        "results/test_engine_predictions.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("All Five Experiments Completed Successfully")
    print("=" * 65)

    print(results_df.round(2).to_string(index=False))

    print("\nResults saved to:")
    print("results/cross_validation_results.csv")
    print("results/test_engine_predictions.csv")


if __name__ == "__main__":
    main()
    


