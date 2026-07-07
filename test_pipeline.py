import os
import pytest
import pandas as pd
from fastapi.testclient import TestClient

# Import components
from train import generate_baseline_data
from serve import app

client = TestClient(app)

def test_generate_baseline_data():
    """Test synthetic data generation logic."""
    df = generate_baseline_data(n_samples=100, seed=42)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 100
    expected_cols = ["request_rate", "error_rate", "latency", "cpu_usage", "is_anomaly"]
    for col in expected_cols:
        assert col in df.columns
    assert df["is_anomaly"].isin([0, 1]).all()

def test_api_health():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data

def test_api_predict():
    """Test model prediction endpoint."""
    payload = {
        "request_rate": 100.0,
        "error_rate": 0.02,
        "latency": 150.0,
        "cpu_usage": 45.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "is_anomaly" in data
    assert "anomaly_probability" in data
    assert data["is_anomaly"] in [0, 1]
    assert 0.0 <= data["anomaly_probability"] <= 1.0
