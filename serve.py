import os
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Anomaly Detection MLOps Serving API", version="1.0.0")

MODEL_FILE = "model.pkl"
METRICS_FILE = "metrics.json"

class PredictRequest(BaseModel):
    request_rate: float = Field(..., description="Server request rate per second")
    error_rate: float = Field(..., description="Server request error rate (0.0 to 1.0)")
    latency: float = Field(..., description="Average request latency in ms")
    cpu_usage: float = Field(..., description="CPU usage percentage (0.0 to 100.0)")

class PredictResponse(BaseModel):
    is_anomaly: int
    anomaly_probability: float

# Global variables for model and metrics
model = None
metrics = None

def load_artifacts():
    global model, metrics
    if os.path.exists(MODEL_FILE):
        try:
            model = joblib.load(MODEL_FILE)
        except Exception as e:
            model = None
    if os.path.exists(METRICS_FILE):
        try:
            with open(METRICS_FILE, "r") as f:
                metrics = json.load(f)
        except Exception as e:
            metrics = None

@app.on_event("startup")
def startup_event():
    load_artifacts()

@app.get("/health")
def health():
    load_artifacts()  # reload artifacts to catch any updates from retraining
    status = "healthy" if model is not None else "degraded"
    return {
        "status": status,
        "model_loaded": model is not None,
        "metrics": metrics
    }

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    global model
    if model is None:
        load_artifacts()
        if model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded. Please train the model first.")
            
    # Prepare input data matching XGBoost features order
    input_data = pd.DataFrame([{
        "request_rate": request.request_rate,
        "error_rate": request.error_rate,
        "latency": request.latency,
        "cpu_usage": request.cpu_usage
    }])
    
    try:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
        
    return PredictResponse(
        is_anomaly=int(prediction),
        anomaly_probability=float(probability)
    )
