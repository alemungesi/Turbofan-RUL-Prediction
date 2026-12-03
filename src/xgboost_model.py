
import pandas as pd
from xgboost import XGBRegressor 

FEATURE_COLUMNS = (
    ["cycle"] +
    [f"setting_{i}" for i in range(1, 4)] +
    [f"sensor_{i}" for i in range(1, 22)]
)

def train_xgboost_model(train_data, random_state=42):
    """
    Train an XGBoost regression model to predict RUL
    """

    # Extract features and target
    X_train = train_data[FEATURE_COLUMNS]
    y_train = train_data['RUL']

    # Create the XGBoost regression model
    model = XGBRegressor(
        objective= "reg:squarederror",
        n_estimators=300,      # number of trees
        max_depth=4,           # how deep each tree can grow
        learning_rate=0.05,    # how much each new tree corrects the previous ones
        subsample=0.8,         # each tree learns from 80% of the rows
        random_state=random_state,
        n_jobs = -1
        )

    # Training the model(Fit the model)
    model.fit(X_train, y_train)

    return model

def predict_xgboost(model, test_data):
    """
    Predict RUL using the trained XGBoost model
    """

    # Extract features
    X_test = test_data[FEATURE_COLUMNS]

    # Make predictions (RUL cannot be negative)
    predictions = model.predict(X_test)

    return predictions

def get_feature_importance(model):
    """
    Return XGBoost built in feature importance 
    """
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_
    })

    return importance.sort_values("importance", ascending=False).reset_index(drop=True)
