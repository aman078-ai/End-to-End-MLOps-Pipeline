import os
import time
import json
import joblib
import logging
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, root_mean_squared_error

# Configure monitoring logger to write to app.log and stdout
log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

# File handler for app.log
file_handler = logging.FileHandler('app.log', mode='a')
file_handler.setFormatter(log_formatter)
file_handler.setLevel(logging.INFO)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)
console_handler.setLevel(logging.INFO)

logger = logging.getLogger("monitor")
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(console_handler)

MODEL_FILE = "model.pkl"
DATA_FILE = "production_data.csv"

def generate_streaming_batch(batch_idx: int, batch_size: int = 50, drift_factor: float = 0.0) -> pd.DataFrame:
    """Generates a batch of streaming production data with optional drift."""
    np.random.seed(42 + batch_idx)
    
    # Feature distribution drift
    mean_request = 100 + drift_factor * 30
    mean_error = 0.02 + drift_factor * 0.08
    mean_latency = 150 + drift_factor * 120
    mean_cpu = 45 + drift_factor * 25
    
    request_rate = np.random.normal(mean_request, 10, batch_size)
    error_rate = np.random.normal(mean_error, 0.005, batch_size)
    error_rate = np.clip(error_rate, 0, 1)
    latency = np.random.normal(mean_latency, 20, batch_size)
    cpu_usage = np.random.normal(mean_cpu, 5, batch_size)
    cpu_usage = np.clip(cpu_usage, 0, 100)
    
    df = pd.DataFrame({
        "request_rate": request_rate,
        "error_rate": error_rate,
        "latency": latency,
        "cpu_usage": cpu_usage
    })
    
    # Label is anomalies relative to current distribution
    z_request = (request_rate - mean_request) / 10
    z_error = (error_rate - mean_error) / 0.005
    z_latency = (latency - mean_latency) / 20
    z_cpu = (cpu_usage - mean_cpu) / 5
    
    score = 0.1 * z_request + 0.4 * z_error + 0.3 * z_latency + 0.2 * z_cpu
    noise = np.random.normal(0, 0.5, batch_size)
    
    df["is_anomaly"] = (score + noise > 0.8).astype(int)
    return df

def run_monitoring():
    logger.info("Starting production monitoring simulation...")
    
    # Check if model exists
    if not os.path.exists(MODEL_FILE):
        logger.error(f"Model file {MODEL_FILE} not found. Please run train.py first.")
        return
        
    model = joblib.load(MODEL_FILE)
    logger.info("Model loaded successfully.")
    
    # Parameters for simulation
    n_batches = 30
    batch_size = 50
    rolling_window_size = 200 # last 4 batches
    
    # Buffer to hold streaming data and predictions
    history_features = []
    history_labels = []
    history_predictions = []
    
    for batch_idx in range(n_batches):
        # Determine drift factor
        if batch_idx < 10:
            drift_factor = 0.0
        elif batch_idx < 20:
            drift_factor = (batch_idx - 10) / 10.0
        else:
            drift_factor = 1.0
            
        # Generate batch
        df_batch = generate_streaming_batch(batch_idx, batch_size, drift_factor)
        X_batch = df_batch.drop(columns=["is_anomaly"])
        y_batch = df_batch["is_anomaly"]
        
        # Predict
        y_pred = model.predict(X_batch)
        y_proba = model.predict_proba(X_batch)[:, 1]
        
        # Calculate metrics for the batch
        batch_acc = accuracy_score(y_batch, y_pred)
        batch_rmse = root_mean_squared_error(y_batch, y_proba)
        
        # Append to historical buffer
        history_features.append(df_batch)
        history_labels.extend(y_batch.tolist())
        history_predictions.extend(y_pred.tolist())
        
        # Calculate rolling metrics (over last rolling_window_size samples)
        rolling_labels = history_labels[-rolling_window_size:]
        rolling_preds = history_predictions[-rolling_window_size:]
        rolling_acc = accuracy_score(rolling_labels, rolling_preds)
        
        logger.info(
            f"Batch {batch_idx:02d} | Drift: {drift_factor:.1f} | "
            f"Batch Acc: {batch_acc:.4f} | Rolling Acc: {rolling_acc:.4f} | "
            f"Batch RMSE: {batch_rmse:.4f}"
        )
        
        # Sleep to simulate time progression
        time.sleep(0.1)
        
    logger.info("Simulation completed.")

if __name__ == "__main__":
    run_monitoring()
