import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

FEATURE_COLUMNS = (
    ["cycle"] +
    [f"setting_{i}" for i in range(1, 4)] +
    [f"sensor_{i}" for i in range(1, 22)]
)

def train_xgboost_model(train_data):
    # Extract features and target
    X_train = train_data[FEATURE_COLUMNS]
    y_train = train_data['RUL']

    # Create the boosting model
    model = GradientBoostingRegressor(
        n_estimators=300,      # number of trees
        max_depth=4,           # how deep each tree can grow
        learning_rate=0.05,    # how much each new tree corrects the previous ones
        subsample=0.8,         # each tree learns from 80% of the rows
        random_state=42
    )

    # Fit the model
    model.fit(X_train, y_train)

    return model

def predict_xgboost(model, test_data):
    # Extract features
    X_test = test_data[FEATURE_COLUMNS]

    # Make predictions (RUL cannot be negative)
    predictions = np.clip(model.predict(X_test), 0, None)

    return predictions

def get_feature_importance(model):
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_
    })

    return importance.sort_values("importance", ascending=False).reset_index(drop=True)
