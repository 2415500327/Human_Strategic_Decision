import pandas as pd

def load_data(path):
    # Use path parameter instead of hardcoded path to improve flexibility
    return pd.read_csv(path)
