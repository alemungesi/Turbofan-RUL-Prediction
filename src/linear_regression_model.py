from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = (
    ["cycle"] +
    [f"setting_{i}" for i in range(1, 4)] +
    [f"sensor_{i}" for i in range(1, 22)]
)

def train_linear_regression_model(train_data):
    """
    Trains a Linear Regression model.
    """

    # Extract features and target
    X_train = train_data[FEATURE_COLUMNS]
    y_train = train_data['RUL']

    # Create a pipeline with scaling and linear regression
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', LinearRegression())
    ])

    # Fit the model
    model.fit(X_train, y_train)

    return model

def predict_linear_regression(model, test_data):
    """
    Makes predictions using the trained Linear Regression model.
    """
    # Extract features
    X_test = test_data[FEATURE_COLUMNS]

    # Make predictions
    predictions = model.predict(X_test)

    return predictions