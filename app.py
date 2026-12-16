from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["model"] = joblib.load("model.joblib")
    yield
    ml_models.clear()


app = FastAPI(title="CNC Machine Failure Prediction API", lifespan=lifespan)


class MachineFeatures(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: MachineFeatures):
    input_df = pd.DataFrame([features.model_dump()])
    model = ml_models["model"]
    prediction = int(model.predict(input_df)[0])
    failure_prob = float(model.predict_proba(input_df)[0][1])
    return {
        "prediction": prediction,
        "failure_probability": round(failure_prob, 4),
    }