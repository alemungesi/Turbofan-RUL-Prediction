from src.data_loader import load_engine_data, load_rul_targets
from src.preprocessing import add_rul_target, split_by_engine
from src.linear_regression_model import train_linear_regression_model, predict_linear_regression
from src.xgboost_model import train_xgboost_model, predict_xgboost 
from src.evaluation import evaluate_model, plot_actual_vs_predicted, clip_rul_predictions, plot_training_history
from src.gru_model import fit_gru_scaler, create_gru_sequences, train_gru_model, predict_gru 


def main():
    '''Main function to execute the RUL prediction pipeline.'''

    #--------------------------------------------------------------
    # 1. Load NASA C-MAPSS FD001 engine data
    #-------------------------------------------------------------

    train_data = load_engine_data("data/raw/train_FD001.txt")
    test_data = load_engine_data("data/raw/test_FD001.txt")
    test_rul_targets = load_rul_targets("data/raw/RUL_FD001.txt")

    print("\nTrain Data Shape:", train_data.shape)
    print("\nTest Data Shape:", test_data.shape)
    print("\nRUL Targets Shape:", test_rul_targets.shape)

    #---------------------------------------------------------------
    # 2. create Remaining Useful Life (RUL) target for training data
    #---------------------------------------------------------------
    train_data_with_rul = add_rul_target(train_data)

    #---------------------------------------------------------------
    # 3. Split the training engines into training/validation sets
    #---------------------------------------------------------------
    train_data, val_data = split_by_engine(
        train_data_with_rul, 
        test_size=0.2, 
        random_state=42)

    print("\nNumber of Training Engines:", train_data["engine_id"].nunique())
    print("\nNumber of Validation Engines:", val_data["engine_id"].nunique())

    print("\nTraining rows:", train_data.shape[0])
    print("\nValidation rows:", val_data.shape[0])

    #---------------------------------------------------------------
    # Models Training and Evaluation would go here
    #---------------------------------------------------------------

    #---------------------------------------------------------------
    # 4. Linear Regression
    #---------------------------------------------------------------

    #We train the model using the 80 training engines 
    linear_model = train_linear_regression_model(train_data)

    #Predicting RUL for the 20 unseen validation engines
    linear_predictions = predict_linear_regression(
        linear_model,
        val_data
    )

    linear_predictions = clip_rul_predictions(linear_predictions)

    #we compare predicted RUL with the actual RUl
    linear_results = evaluate_model(val_data["RUL"],
                                   linear_predictions)
    print("\nLinear Regression Baseline")
    print("-" * 40)

    print(
        f"Validation MAE: "
        f"{linear_results['MAE']:.2f} cycles"
    )

    print(
        f"Validation RMSE: "
        f"{linear_results['RMSE']:.2f} cycles"
    )

    print(
        f"Validation NASA Score: "
        f"{linear_results['NASA Score']:.2f}"
        )

    #Creating Actuals Vs Predicted RUL plots
    plot_actual_vs_predicted(
        val_data["RUL"],
        linear_predictions,
        "Linear Regression",
        "figures/linear_regression_actual_vs_predicted.png"
    )

    print(
        "\nLinear Regression plot was saved to: "
        "figures/linear_regression_actual_vs_predicted.png"
    )

    #--------------------------------------------------------
    #4. XGBoost
    #--------------------------------------------------------

    xgboost_model = train_xgboost_model(train_data)

    xgboost_predictions = predict_xgboost(
        xgboost_model,
        val_data
    )

    #prevent negative RUL predictions
    xgboost_predictions=clip_rul_predictions(
        xgboost_predictions
    )

    xgboost_results = evaluate_model(
        val_data["RUL"],
        xgboost_predictions
    )

    plot_actual_vs_predicted(
        val_data["RUL"],
        xgboost_predictions,
        "XGBoost",
        "figures/xgboost_actual_vs_predicted.png"
    )

    print(
        "\nXGBoost plot was saved to: "
        "figures/xgboost_actual_vs_predicted.png"
    )

    print("\nXGBoost")
    print("-" *40)
    print(
        f"Validation MAE: "
        f"{xgboost_results['MAE']:.2f} Cycles"
    )

    print(
        f"Validation RMSE: "
        f"{xgboost_results['RMSE']:.2f} Cycles"
    )

    print(
        f"Validation NASA Score: "
        f"{xgboost_results['NASA Score']:.2f}"
    )


    #----------------------------------------------------------
    # 5. Gated Recurent Unit(GRU)
    #----------------------------------------------------------

    # Fit scaler using training data only
    gru_scaler = fit_gru_scaler(train_data)

    #Create training sequences
    X_train_gru, y_train_gru, train_indices = create_gru_sequences(
        train_data, gru_scaler)

    #Create validation sequences
    X_val_gru, y_val_gru, val_indices = create_gru_sequences(
        val_data, gru_scaler)


    print("\nGRU Data Preparation")
    print("-" * 40)

    print("Training sequences:", X_train_gru.shape)
    print("Training targets:", y_train_gru.shape)
    print("Validation sequences:", X_val_gru.shape)
    print("Validation targets:", y_val_gru.shape)


    #Train the GRU model
    print("\n Training the GRU Model")
    print("-"*40)

    gru_model, gru_history = train_gru_model(
        X_train_gru, y_train_gru, X_val_gru, y_val_gru,
        epochs = 50, batch_size=64
    )


    #Predict RUL for validation sequences 
    gru_predictions = predict_gru(gru_model, X_val_gru)

    #prevent negative RUL predictions
    gru_predictions = clip_rul_predictions(gru_predictions)

    #Evaluate the performance of GRu

    gru_results = evaluate_model(
        y_val_gru, gru_predictions
    )

    print("\nGRu")
    print("-"*40)

    print(f"Validation MAE: "
          f"{gru_results['MAE']:.2f} cycles")

    print(f"Validation RMSE: "
          f"{gru_results['RMSE']:.2f} cycles")

    print(f"Validation NASA Score: "
          f"{gru_results['NASA Score']:.2f}")

    #Ploting actual vesus predicted RUL 
    plot_actual_vs_predicted(y_val_gru, gru_predictions,
                             "GRU","figures/gru_actual_vs_predicted.png")

    print("\nGRU plot was saved to: "
          "figures/gru_actual_vs_predicted.png")


    #-------------------------------------------------------------------------
    #6. Fair VAlidation Model Comparison
    #-------------------------------------------------------------------------

    #We select the same validation observations used by GRU

    common_val_data = val_data.loc[val_indices]

    #Verify that RUL targets are correctly alligned

    assert(
        common_val_data["RUL"].to_numpy() == y_val_gru
        ).all (), "Validation targets are not aligned"

    #Linear Regression 

    linear_common_predictions = clip_rul_predictions(predict_linear_regression(
        linear_model,common_val_data))

    #XGBoost predictions
    xgboost_common_predictions = clip_rul_predictions(predict_xgboost(
        xgboost_model,common_val_data))

    # Evaluate all models on identical observations

    linear_common_results = evaluate_model(
        y_val_gru,linear_common_predictions)

    xgboost_common_results = evaluate_model(
        y_val_gru,xgboost_common_predictions)

    gru_common_results = evaluate_model(
        y_val_gru,gru_predictions)


    print("\nFair Validation Model Comparison")
    print("-" * 65)

    print("Common validation observations:",len(common_val_data))

    for model_name, results in [
        ("Linear Regression", linear_common_results),
        ("XGBoost", xgboost_common_results),
        ("GRU", gru_common_results)]:

        print((f"\n{model_name}"))
        print(f"MAE: {results['MAE']:.2f} cycles")
        print(f"RMSE: {results['RMSE']:.2f} cycles")
        print(f"NASA Score: {results['NASA Score']:.2f}")


    #Plotting GRU Training Convergence 
    plot_training_history(gru_history,
                          "figures/gru_training_history.png")

    print("\nGRU training history plot was saved to: "
          "figures/gru_training_history.png")


    #Final Evaluation
    #Model Comparison
    #Save Results

if __name__ == "__main__":
    main()
