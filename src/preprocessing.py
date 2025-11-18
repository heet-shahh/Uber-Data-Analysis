import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs cleaning steps:
    1. Filters for Uber only.
    2. Drops rows with missing price.
    """
    # Filter for Uber
    df = df[df['cab_type'] == 'Uber'].copy()
    
    # Drop null prices
    df = df.dropna(subset=['price'])
    
    return df

def get_pipeline(model):
    """
    Returns a pipeline containing preprocessing and the model.
    We use OrdinalEncoder to simulate LabelEncoding for features.
    """
    # Based on your RFE results, these are the best 5 features
    categorical_cols = ['source', 'destination', 'product_id', 'name']
    numerical_cols = ['distance']

    # Define the preprocessing for categorical columns (Ordinal Encoding)
    # handle_unknown='use_encoded_value' allows the model to handle new categories gracefully
    categorical_transformer = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', categorical_transformer, categorical_cols),
            ('num', 'passthrough', numerical_cols)
        ]
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ],
    memory=None)
    
    return pipeline

def split_data(df: pd.DataFrame, target: str = 'price', test_size: float = 0.2):
    """
    Selects specific features and splits data.
    """
    # Using the top 5 features identified in your notebook
    features = ['source', 'destination', 'product_id', 'name', 'distance']
    
    X = df[features]
    y = df[target]
    
    return train_test_split(X, y, test_size=test_size, random_state=42)