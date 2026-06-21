import os
import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, root_mean_squared_error
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("train")

DATA_FILE = "production_data.csv"
MODEL_FILE = "model.pkl"
METRICS_FILE = "metrics.json"

def generate_baseline_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generates synthetic baseline dataset simulating server/network metrics."""
    logger.info(f"Generating {n_samples} baseline synthetic samples...")
    np.random.seed(seed)
    
    # Features under normal conditions
    request_rate = np.random.normal(100, 10, n_samples)
    error_rate = np.random.normal(0.02, 0.005, n_samples)
    error_rate = np.clip(error_rate, 0, 1) # bound error rate
    latency = np.random.normal(150, 20, n_samples)
    cpu_usage = np.random.normal(45, 5, n_samples)
    cpu_usage = np.clip(cpu_usage, 0, 100)
    
    df = pd.DataFrame({
        "request_rate": request_rate,
        "error_rate": error_rate,
        "latency": latency,
        "cpu_usage": cpu_usage
    })
    
    # Calculate anomaly score (linear combination + noise)
    z_request = (request_rate - 100) / 10
    z_error = (error_rate - 0.02) / 0.005
    z_latency = (latency - 150) / 20
    z_cpu = (cpu_usage - 45) / 5
    
    score = 0.1 * z_request + 0.4 * z_error + 0.3 * z_latency + 0.2 * z_cpu
    noise = np.random.normal(0, 0.5, n_samples)
    
    # Anomaly threshold: top ~10% are anomalies under baseline
    df["is_anomaly"] = (score + noise > 0.8).astype(int)
    
    return df

def train():
    # 1. Load or Generate Dataset
    if os.path.exists(DATA_FILE):
        logger.info(f"Found production/retraining data: {DATA_FILE}. Loading...")
        try:
            df = pd.read_csv(DATA_FILE)
            logger.info(f"Successfully loaded {len(df)} samples from {DATA_FILE}")
        except Exception as e:
            logger.error(f"Error loading {DATA_FILE}: {e}. Falling back to baseline data generation.")
            df = generate_baseline_data()
    else:
        logger.info("No production data file found. Creating baseline dataset.")
        df = generate_baseline_data()
        
    # Verify we have the target column
    if "is_anomaly" not in df.columns:
        raise ValueError("Target column 'is_anomaly' missing from training dataset.")
        
    X = df.drop(columns=["is_anomaly"])
    y = df["is_anomaly"]
    
    # 2. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    logger.info(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    logger.info(f"Class distribution - Train: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")
    
    # 3. Model Definition and Training
    logger.info("Initializing XGBoost classifier...")
    model = XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss'
    )
    
    logger.info("Fitting model...")
    model.fit(X_train, y_train)
    
    # 4. Evaluation
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    rmse = root_mean_squared_error(y_test, y_proba)
    
    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "rmse": float(rmse),
        "dataset_size": int(len(df)),
        "retrained": os.path.exists(DATA_FILE)
    }
    
    logger.info(f"Evaluation Metrics:")
    logger.info(f"  Accuracy:  {acc:.4f}")
    logger.info(f"  Precision: {prec:.4f}")
    logger.info(f"  Recall:    {rec:.4f}")
    logger.info(f"  F1 Score:  {f1:.4f}")
    logger.info(f"  RMSE:      {rmse:.4f}")
    
    # 5. Save Artifacts
    logger.info(f"Saving model to {MODEL_FILE}...")
    joblib.dump(model, MODEL_FILE)
    
    logger.info(f"Saving baseline metrics to {METRICS_FILE}...")
    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=4)
        
    logger.info("Training script completed successfully!")

if __name__ == "__main__":
    train()
