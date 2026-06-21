# End-to-End MLOps Pipeline with Automated Monitoring & Retraining

An automated machine learning operations (MLOps) pipeline featuring synthetic server telemetry logs generation, live production monitoring, real-time data drift detection, and closed-loop self-healing retraining.

---

## 🏗️ Architecture Overview

The system is designed as a modular, self-healing ML system:

```mermaid
graph TD
    A[train.py - Baseline Training] -->|1. Generates model.pkl & metrics.json| B[(Model Registry)]
    C[monitor.py - Production Simulation] -->|2. Loads model.pkl| C
    C -->|3. Streams live telemetry & evaluates| D{Drift Monitor}
    D -->|4. Rolling Acc >= 85%| C
    D -->|5. Rolling Acc < 85%| E[ALERT: Performance Drifted]
    E -->|6. Save production_data.csv| F[Programmatic Retrain Subprocess]
    F -->|7. Calls train.py| A
    A -->|8. Overwrites model.pkl & metrics.json| B
    F -->|9. Reloads model.pkl| C
```

1. **`train.py` (Training Script)**: Establishes baseline models on normal operational data or retrains the model on updated distributions when `production_data.csv` is present. Saves model binaries to `model.pkl` and validation metrics to `metrics.json`.
2. **`monitor.py` (Monitoring & Simulation)**: Simulates production streaming of telemetry data (error rates, requests/sec, latencies, CPU utilization). Introduces synthetic data drift over time to simulate degrading performance.
3. **Automated Retraining Loop**: Calculates rolling accuracy over a sliding window. Once performance dips below **85%**, it generates a representation of the new drifted distribution, saves it, programmatically executes the training script via python's `subprocess` engine, and reloads the newly optimized model.

---

## 📊 Data Drift Mechanics

Data drift occurs when statistical distributions of input features shift over time, rendering static models obsolete.
- **Normal Conditions**: Server telemetry exhibits low latency (~150ms), low CPU (~45%), low error rate (~2%), and normal traffic flow (~100 req/s).
- **Drift Simulation**: Telemetry gradually transitions into high load states (latency spikes to ~270ms, CPU increases to ~70%, errors climb to ~10%).
- **Model Degradation**: Because the baseline model was trained under normal operational statistics, it misclassifies the shifted normal logs as anomalies, causing prediction accuracy to plunge below **20%**.
- **Self-Healing Trigger**: The system monitors **rolling accuracy**. If it falls below **85%**, it raises a `CRITICAL` alert:
  `[ALERT] Model performance drifted. Automated retrain triggered.`
  It then launches the retraining phase, bringing accuracy back to baseline levels (~87%+).

---

## 🛠️ Local Development Setup

### 1. Initialize Python Environment & Install Dependencies
Ensure you have Python 3.10+ installed.
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate

# Install required libraries
pip install -r requirements.txt
```

### 2. Run Baseline Training
```bash
python train.py
```
This will train the initial model and create:
- `model.pkl` (XGBoost binary classification artifact)
- `metrics.json` (baseline evaluation metrics)

### 3. Run Production Simulation and Monitor
```bash
python monitor.py
```
This script will:
- Stream simulated batches.
- Log real-time statistics to the screen and to `app.log`.
- Trigger the subprocess training loop, overwrite `model.pkl`, reload the model, and log the critical alert.

---

## 🐳 Containerization (Docker)

To run the pipeline identically in any environment:

### 1. Build the Docker Image
```bash
docker build -t mlops-pipeline .
```

### 2. Run the Container
```bash
docker run --rm mlops-pipeline
```
This runs the entire end-to-end flow: train baseline, start simulator, trigger retraining, and successfully complete the pipeline.
