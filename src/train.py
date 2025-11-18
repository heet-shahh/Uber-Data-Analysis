import os
import argparse
import time
import pandas as pd
import numpy as np
import joblib
import mlflow
from mlflow import sklearn as mlflow_sklearn
from mlflow.tracking import MlflowClient
from mlflow.models.signature import infer_signature

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Local imports
from data_loader import load_data
from preprocessing import clean_data, get_pipeline, split_data

def eval_metrics(actual, pred):
    mae = mean_absolute_error(actual, pred)
    mse = mean_squared_error(actual, pred)
    rmae = np.sqrt(mse)
    r2 = r2_score(actual, pred)
    return mae, mse, rmae, r2

def run_experiments(data_path):
    # 1. Data Ingestion & Cleaning
    df = load_data(data_path)
    df = clean_data(df)
    
    # 2. Split Data
    X_train, X_test, y_train, y_test = split_data(df)
    
    # 3. Define Experiments
    experiments = [
        {
            "name": "Linear Regression",
            "model": LinearRegression(),
            "params": {}
        },
        {
            "name": "Decision Tree",
            "model": DecisionTreeRegressor(random_state=0, max_depth=9),
            "params": {"max_depth": 9}
        },
        {
            "name": "Random Forest",
            "model": RandomForestRegressor(
                n_estimators=30, max_depth=20, min_samples_split=10, random_state=0
            ),
            "params": {"n_estimators": 30, "max_depth": 20, "min_samples_split": 10}
        },
        {
            "name": "XGBoost",
            "model": xgb.XGBRegressor(n_estimators=300, reg_lambda=1, gamma=2, max_depth=9),
            "params": {"n_estimators": 300, "reg_lambda": 1, "gamma": 2, "max_depth": 9}
        }
    ]

    # 4. Setup MLflow
    mlflow_uri = os.environ.get('MLFLOW_TRACKING_URI', 'http://mlflow:5000')
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("Uber_Price_Prediction_Benchmarking")

    best_model = None
    best_score = -999
    best_run_id = None
    client = MlflowClient()


    for exp in experiments:
        run_name = exp["name"]
        model = exp["model"]
        params = exp["params"]
        
        print(f"Running experiment: {run_name}...")

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id

            pipeline = get_pipeline(model)
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            mae, mse, rmae, r2 = eval_metrics(y_test, predictions)

            print(f"  MAE: {mae:.4f}, R2: {r2:.4f}")

            mlflow.log_params(params)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmae", rmae)
            mlflow.log_metric("r2", r2)

            # Log model signature
            signature = infer_signature(X_train, pipeline.predict(X_train))
            # Log pipeline model
            mlflow_sklearn.log_model(pipeline, name = "model", signature=signature)
            # Select best model based on R2 (or any metric)
            if r2 > best_score:
                best_score = r2
                best_model = exp["name"]
                best_run_id = run_id
    
    # 5. Register **only** the best model
    print(f"\nBest model: {best_model} (R²={best_score:.4f})")

    result = mlflow.register_model(
        model_uri=f"runs:/{best_run_id}/model",
        name="UberPricePredictor"
    )

    # Give registry 2–3 seconds to sync
    time.sleep(3)

    client.transition_model_version_stage(
        name="UberPricePredictor",
        version=result.version,
        stage="Production"
    )
    print("Best model registered to.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/rideshare_kaggle.csv")
    args = parser.parse_args()
    
    run_experiments(args.data_path)