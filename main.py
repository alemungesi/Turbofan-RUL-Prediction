from src.data_loader import load_engine_data, load_rul_targets
from src.preprocessing import add_rul_target, split_by_engine
from src.linear_regression_model import train_linear_regression_model, predict_linear_regression
from src.xgboost_model import train_xgboost_model, predict_xgboost 
from src.evaluation import evaluate_model, plot_actual_vs_predicted, clip_rul_predictions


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



    #GRU

    #Final Evaluation
    #Model Comparison
    #Save Results

if __name__ == "__main__":
    main()
