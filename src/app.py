import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

MODEL_NAME = "UberPricePredictor"
MODEL_STAGE = "Production"

# Load model from MLflow Registry
model = mlflow.pyfunc.load_model(
    model_uri=f"models:/{MODEL_NAME}/{MODEL_STAGE}"
)

class RideData(BaseModel):
    distance: float
    surge_multiplier: float
    temperature: float
    hour: int
    weekday: int

@app.post("/predict")
def predict(data: RideData):
    df = pd.DataFrame([data.dict()])
    prediction = model.predict(df)
    return {"prediction": float(prediction[0])}
