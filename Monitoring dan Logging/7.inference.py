"""
7.inference.py
===============
Kriteria 4: Model serving and inference endpoint.
Serves the MLflow model via Flask with Prometheus metrics exporter.

Usage:
    python 7.inference.py

Endpoints:
    POST /predict          - Make predictions
    GET  /health           - Health check
    GET  /metrics          - Prometheus metrics
    GET  /model-info       - Model metadata
"""

import json
import os
import time
import warnings

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    Summary,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

warnings.filterwarnings("ignore")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Prometheus Metrics (10+ metrics for Advanced criteria)
# ---------------------------------------------------------------------------

# 1. Total prediction requests
PREDICTION_REQUESTS_TOTAL = Counter(
    "prediction_requests_total",
    "Total number of prediction requests",
    ["method", "endpoint", "status"],
)

# 2. Prediction latency histogram
PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction request latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)

# 3. Prediction latency summary
PREDICTION_LATENCY_SUMMARY = Summary(
    "prediction_latency_summary_seconds",
    "Summary of prediction latency",
)

# 4. Predicted price distribution
PREDICTED_PRICE = Histogram(
    "predicted_price_distribution",
    "Distribution of predicted house prices",
    buckets=[100000, 300000, 500000, 750000, 1000000, 1500000, 2000000, 3000000, 5000000],
)

# 5. Active requests gauge
ACTIVE_REQUESTS = Gauge(
    "active_requests",
    "Number of currently active requests",
)

# 6. Model load status
MODEL_LOADED = Gauge(
    "model_loaded",
    "Whether the model is loaded (1) or not (0)",
)

# 7. Total errors
ERROR_COUNT = Counter(
    "error_count_total",
    "Total number of errors",
    ["error_type"],
)

# 8. Request payload size
REQUEST_SIZE = Histogram(
    "request_payload_bytes",
    "Size of request payloads in bytes",
    buckets=[100, 500, 1000, 5000, 10000, 50000],
)

# 9. Number of features in request
FEATURES_COUNT = Histogram(
    "features_per_request",
    "Number of features in each prediction request",
    buckets=[1, 5, 10, 15, 20, 25],
)

# 10. Batch size of predictions
BATCH_SIZE = Histogram(
    "prediction_batch_size",
    "Number of samples in each prediction batch",
    buckets=[1, 5, 10, 25, 50, 100, 500],
)

# 11. Health check counter
HEALTH_CHECK_TOTAL = Counter(
    "health_check_total",
    "Total number of health check requests",
)

# 12. Model info requests
MODEL_INFO_REQUESTS = Counter(
    "model_info_requests_total",
    "Total number of model info requests",
)

# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
MODEL = None
MODEL_INFO = {}


def load_model():
    """Load the MLflow model from the local mlruns directory."""
    global MODEL, MODEL_INFO

    # Try loading from various locations
    model_paths = [
        os.path.join(os.path.dirname(__file__), "..", "Membangun_model", "mlruns"),
        os.path.join(os.path.dirname(__file__), "..", "Workflow-CI", "MLProject", "mlruns"),
        "mlruns",
    ]

    for base_path in model_paths:
        if os.path.exists(base_path):
            # Find the latest run
            for exp_dir in sorted(os.listdir(base_path)):
                exp_path = os.path.join(base_path, exp_dir)
                if os.path.isdir(exp_path) and exp_dir.isdigit():
                    for run_dir in sorted(os.listdir(exp_path), reverse=True):
                        model_path = os.path.join(
                            exp_path, run_dir, "artifacts", "model"
                        )
                        if not os.path.exists(model_path):
                            model_path = os.path.join(
                                exp_path, run_dir, "artifacts", "random_forest_model"
                            )
                        if os.path.exists(model_path):
                            try:
                                MODEL = mlflow.sklearn.load_model(model_path)
                                MODEL_INFO = {
                                    "model_path": model_path,
                                    "run_id": run_dir,
                                    "status": "loaded",
                                }
                                MODEL_LOADED.set(1)
                                print(f"[✓] Model loaded from: {model_path}")
                                return True
                            except Exception as e:
                                print(f"[!] Failed to load from {model_path}: {e}")

    # Fallback: train a quick model
    print("[!] No MLflow model found. Training a fallback model...")
    try:
        from sklearn.ensemble import RandomForestRegressor

        # Load preprocessed data
        preprocess_dir = os.path.join(
            os.path.dirname(__file__),
            "..",
            "preprocessing",
            "Melbourne_housing_preprocessing",
        )
        train_df = pd.read_csv(os.path.join(preprocess_dir, "train.csv"))
        X_train = train_df.drop(columns=["Price"])
        y_train = train_df["Price"]

        MODEL = RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
        )
        MODEL.fit(X_train, y_train)
        MODEL_INFO = {"model_path": "fallback", "status": "trained_inline"}
        MODEL_LOADED.set(1)
        print("[✓] Fallback model trained successfully.")
        return True
    except Exception as e:
        MODEL_LOADED.set(0)
        print(f"[✗] Could not load or train model: {e}")
        return False


# ---------------------------------------------------------------------------
# Flask Endpoints
# ---------------------------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    """Make a prediction using the loaded model."""
    ACTIVE_REQUESTS.inc()
    start_time = time.time()

    try:
        data = request.get_json(force=True)
        REQUEST_SIZE.observe(len(request.data))

        if MODEL is None:
            ERROR_COUNT.labels(error_type="model_not_loaded").inc()
            PREDICTION_REQUESTS_TOTAL.labels(
                method="POST", endpoint="/predict", status="500"
            ).inc()
            return jsonify({"error": "Model not loaded"}), 500

        # Accept both single and batch predictions
        if "data" in data:
            df = pd.DataFrame(data["data"])
        elif "features" in data:
            df = pd.DataFrame([data["features"]])
        else:
            df = pd.DataFrame([data])

        FEATURES_COUNT.observe(len(df.columns))
        BATCH_SIZE.observe(len(df))

        predictions = MODEL.predict(df)

        # Record predictions in histogram
        for pred in predictions:
            PREDICTED_PRICE.observe(pred)

        latency = time.time() - start_time
        PREDICTION_LATENCY.observe(latency)
        PREDICTION_LATENCY_SUMMARY.observe(latency)
        PREDICTION_REQUESTS_TOTAL.labels(
            method="POST", endpoint="/predict", status="200"
        ).inc()

        return jsonify(
            {
                "predictions": predictions.tolist(),
                "count": len(predictions),
                "latency_ms": round(latency * 1000, 2),
            }
        )

    except Exception as e:
        ERROR_COUNT.labels(error_type="prediction_error").inc()
        PREDICTION_REQUESTS_TOTAL.labels(
            method="POST", endpoint="/predict", status="500"
        ).inc()
        return jsonify({"error": str(e)}), 500

    finally:
        ACTIVE_REQUESTS.dec()


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    HEALTH_CHECK_TOTAL.inc()
    status = "healthy" if MODEL is not None else "unhealthy"
    return jsonify({"status": status, "model_loaded": MODEL is not None})


@app.route("/metrics", methods=["GET"])
def metrics():
    """Prometheus metrics endpoint."""
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


@app.route("/model-info", methods=["GET"])
def model_info():
    """Return model metadata."""
    MODEL_INFO_REQUESTS.inc()
    return jsonify(MODEL_INFO)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Melbourne Housing - Model Serving & Monitoring")
    print("=" * 60)

    load_model()

    app.run(host="0.0.0.0", port=5001, debug=False)
