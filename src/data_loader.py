import pandas as pd

#columns names used the NASA C-MAPSS dataset
COLUMNS_NAMES = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def load_engine_data(file_path):
    """
    Load C-MAPSS engine data from a CSV file.
    Parameters
    ----------
    file_path : str
        Path to the NASA train or test CSV file.
    returns
    -------
    pd.DataFrame
        Loaded engine data with appropriate column names.
    """
    data = pd.read_csv(
        file_path, 
        sep=r"\s+", 
        header=None, 
        names=COLUMNS_NAMES)
    return data

def load_rul_targets(file_path):
    """
    Load the true RUL targets for the official NASA C-MAPSS test dataset.
    """
    rul = pd.read_csv(
        file_path, 
        sep=r"\s+", 
        header=None, 
        names=["RUL"])

   #NASA lists the targets in engine ordder ie. 
   # the first row corresponds to engine 1, the second row to engine 2, etc.
    rul["engine_id"] = range(1, len(rul) + 1)

    return rul[["engine_id", "RUL"]]

if __name__ == "__main__":
    # Example usage
    train_data = load_engine_data("data/raw/train_FD001.txt")
    test_data = load_engine_data("data/raw/test_FD001.txt")
    rul_targets = load_rul_targets("data/raw/RUL_FD001.txt")

    print("\nTrain Data Shape:")
    print(train_data.shape)
    print("\nTest Data Shape:")
    print(test_data.shape)
    print("\nRUL Targets Shape:")
    print(rul_targets.shape)

    print("\nNumber of Training Engines:") 
    print(train_data["engine_id"].nunique())
    print("\nNumber of Test Engines:")
    print(test_data["engine_id"].nunique())

    print("\nFirst 5 rows of Training Data:")
    print(train_data.head())
    print("\nFirst 5 rows of Test Data:")
    print(test_data.head())
    print("\nFirst 5 rows of RUL Targets:")
    print(rul_targets.head())