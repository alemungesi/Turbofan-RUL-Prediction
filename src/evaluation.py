import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt 

def calculate_nasa_score(y_true, y_pred):
    """
    Calculates the NASA asymetric RUL prediction score. 
    Lower score is better.
    """
    #We convert velaues to Numpy arrays for easier manipulation
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    #prediction error
    errors = y_pred - y_true

    # NASA assymetric score

    score = np.where(
        errors < 0,
        np.exp(-errors / 13) - 1,
        np.exp(errors / 10) - 1
    )

    return np.sum(score)

def evaluate_model(y_true, y_pred):
    """
    Evaluate the RUL models using RMSE, MAE, and NASA score.
    """
    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    nasa_score = calculate_nasa_score(y_true, y_pred)

    return {
        "RMSE": rmse,
        "MAE": mae,
        "NASA Score": nasa_score
    }

def clip_rul_predictions(predictions):
    """
    Ensures predicted RUL values are non-negative
    """
    return np.clip(predictions, 0, None)


def plot_actual_vs_predicted(y_true, y_pred, model_name, save_path):
    """
    Plot actual RUL values against predicted RUL values
    and save the figure.
    """

    plt.figure(figsize=(7,6))

    #scatter plot of actual versus predicted RUL
    plt.scatter(y_true, y_pred, alpha=0.5,
                color="blue", label="Predicted RUL")

    #perfect prediction reference line 
    minimum = min(y_true.min(), y_pred.min())
    maximum = max(y_true.max(), y_pred.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle = "--",
        color="red",
        linewidth=2,
        label="Perfect Prediction"
    )

    plt.xlabel("Actual RUL (cycles)")
    plt.ylabel("predicted RUL (cycles)")
    plt.title(f"{model_name}: Actual vs Predicted RUL")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi = 300)
    plt.close()

