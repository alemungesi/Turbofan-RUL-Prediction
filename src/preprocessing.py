import pandas as pd
from sklearn.model_selection import train_test_split

def add_rul_target(data):
    """
    Adds a Remaining Useful Life (RUL) target column to the training dataset based on the maximum cycle for each unit.
    """
    data = data.copy()

    
    # find the final cycle for each engine
    data["max_cycles"] = data.groupby("engine_id")['cycle'].transform('max')

    #RUL = Final Cycle - Current Cycle  
    data['RUL'] = data['max_cycles'] - data['cycle']

    return data
    
def split_by_engine(data, test_size=0.2, random_state=42):
    """
    Splits the dataset by engine so that the same engine 
    cannot appear in both the training and validation set.
    """
    # Get unique engine IDs
    engines_ids= data['engine_id'].unique()

    # Split engine IDs into train and test sets
    train_engines, test_engines = train_test_split(
        engines_ids, test_size=test_size, random_state=random_state)

    # Create train and test datasets based on engine IDs
    train_data = data[data['engine_id'].isin(train_engines)].copy()
    test_data = data[data['engine_id'].isin(test_engines)].copy()

    return train_data, test_data
