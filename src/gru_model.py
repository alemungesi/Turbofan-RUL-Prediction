import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Input, GRU, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

FEATURE_COLUMNS = (
    ["cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range (1, 22)]
)

# Number of consecutive operating cycles used by the GRU
SEQUENCE_LENGTH = 30

#Reproducibility
tf.config.experimental.enable_op_determinism()

def fit_gru_scaler(train_data):
    """
    fit the feature scaller using the training data only
    """

    scaler = StandardScaler()
    scaler.fit(
        train_data[FEATURE_COLUMNS]
    ) 

    return scaler 

def create_gru_sequences(
    data,
    scaler,
    sequence_length=SEQUENCE_LENGTH
):

    """
    Convert engine data into sliding sequences for the GRU.
    Each sequence contains 30 consecutive operating cycles.
    The target is the RUL at the final cycle of that sequence.
    """

    sequences = []
    targets = []
    target_indices = []

    # Process each engine independently
    for engine_id, engine_data in data.groupby("engine_id"):
        engine_data = engine_data.sort_values("cycle")

        # Scale features using scaler fitted on training data

        scaled_features = scaler.transform(
            engine_data[FEATURE_COLUMNS]
        )

        # Create sliding windows
        for end in range (sequence_length, len(engine_data) +1):
            start = end - sequence_length

            sequence = scaled_features[start:end]
            target = engine_data["RUL"].iloc[end - 1]
            target_index = engine_data.index[end -1]

            sequences.append(sequence)
            targets.append(target)
            target_indices.append(target_index)

    return (np.array(sequences),np.array(targets),np.array(target_indices))

def build_gru_model(
        sequence_length=SEQUENCE_LENGTH, 
        number_of_features=len(FEATURE_COLUMNS)):
    """
    Build the GRU neural network.
    """

    model = Sequential([Input(shape=(sequence_length, number_of_features)),
                        GRU(units= 64),
                        Dense(units=32, activation="relu"),
                        Dense(units = 1)])
    model.compile(optimizer = Adam(learning_rate=0.001),
                  loss = "mse", metrics=["mae"])

    return model 

def train_gru_model(X_train, y_train, X_val, y_val, epochs =50, batch_size = 64, random_state=42):
    """
    Train the GRU model using early stoping
    """

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(random_state)

    model = build_gru_model(sequence_length=X_train.shape[1],
                            number_of_features=X_train.shape[2])
    early_stopping = EarlyStopping(
        monitor="val_loss", 
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(X_train, y_train, validation_data= (X_val,y_val), 
                        epochs = epochs,
                        batch_size=batch_size,
                        callbacks=[early_stopping],
                        verbose=1
    )

    return model, history 

def predict_gru(model, X):
    """
    Predict RUL using the trained GRU model.
    """

    predictions = model.predict(X, verbose=0)

    return predictions.reshape(-1)

def create_last_sequence_per_engine(data, scaler, sequence_length=SEQUENCE_LENGTH):

    """
    Creating the final 30-cycle sequence for each engine.
    This will later be used to for official NASA test set, where one RUL  prediuction is required per engine
    """
    sequences = []
    engine_ids = []
    
    for engine_id, engine_data in data.groupby("engine_id"):
        engine_data = engine_data.sort_values("cycle")

        if len(engine_data) < sequence_length:
            continue

        scaled_features = scaler.transform(engine_data[FEATURE_COLUMNS])

        final_sequence = scaled_features[-sequence_length: ]

        sequences.append(final_sequence)
        engine_ids.append(engine_id)

    return(np.array(sequences),np.array(engine_ids))



        
