import pandas as pd
import os

def load_data(filepath: str) -> pd.DataFrame:
    """Loads the CSV data from the specified path."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found at {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df