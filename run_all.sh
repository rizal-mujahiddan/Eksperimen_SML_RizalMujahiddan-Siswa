#!/usr/bin/env bash
# =============================================================
# run_all.sh — Master Execution Script
# =============================================================
# Runs the entire Melbourne Housing ML pipeline end-to-end:
#   1. Preprocessing
#   2. Model Training (with tuning + manual MLflow logging)
#   3. Model Serving (Flask + Prometheus metrics)
#   4. Prometheus Exporter
#   5. Prometheus + Grafana (via Docker Compose)
#   6. Inference Test (generate traffic)
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh
#
# Prerequisites:
#   - micromamba environment 'data' activated
#   - Docker and Docker Compose installed (for monitoring)
# =============================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

echo "============================================================"
echo "  Melbourne Housing ML Pipeline — Full Execution"
echo "  Project Root: $PROJECT_ROOT"
echo "============================================================"

# ---------------------------------------------------------------
# Step 1: Preprocessing
# ---------------------------------------------------------------
echo ""
echo "[Step 1/6] Running preprocessing pipeline..."
python preprocessing/automate_RizalMujahiddan-siswa.py \
    --input Melbourne_housing_FULL.csv \
    --output preprocessing/Melbourne_housing_preprocessing

# Also copy preprocessed data to Workflow-CI/MLProject for CI
echo "[Step 1/6] Copying preprocessed data to Workflow-CI..."
cp -r preprocessing/Melbourne_housing_preprocessing \
    Workflow-CI/MLProject/Melbourne_housing_preprocessing 2>/dev/null || true

# Also ensure Membangun_model can find the data
cp -r preprocessing/Melbourne_housing_preprocessing \
    Membangun_model/Melbourne_housing_preprocessing 2>/dev/null || true

echo "[Step 1/6] ✓ Preprocessing complete."

# ---------------------------------------------------------------
# Step 2: Model Training (Basic + Tuned with manual logging)
# ---------------------------------------------------------------
echo ""
echo "[Step 2/6] Training basic model (manual MLflow logging)..."
cd "$PROJECT_ROOT/Membangun_model"
python modelling.py

echo ""
echo "[Step 2/6] Training tuned model (GridSearchCV + manual logging)..."
python modelling_tuning.py

cd "$PROJECT_ROOT"
echo "[Step 2/6] ✓ Model training complete. Check mlruns/ for results."

# ---------------------------------------------------------------
# Step 3: Start Model Serving (Flask inference server)
# ---------------------------------------------------------------
echo ""
echo "[Step 3/6] Starting Flask inference server on port 5001..."
python "Monitoring dan Logging/7.inference.py" &
SERVE_PID=$!
echo "[Step 3/6] ✓ Inference server PID: $SERVE_PID"

# Wait for server to start
sleep 5

# ---------------------------------------------------------------
# Step 4: Start Prometheus Exporter
# ---------------------------------------------------------------
echo ""
echo "[Step 4/6] Starting Prometheus exporter on port 8000..."
python "Monitoring dan Logging/3.prometheus_exporter.py" &
EXPORTER_PID=$!
echo "[Step 4/6] ✓ Exporter PID: $EXPORTER_PID"

sleep 2

# ---------------------------------------------------------------
# Step 5: Start Prometheus + Grafana (Docker Compose)
# ---------------------------------------------------------------
echo ""
echo "[Step 5/6] Starting Prometheus + Grafana via Docker Compose..."
cd "$PROJECT_ROOT/Monitoring dan Logging"

if command -v docker &>/dev/null; then
    docker compose up -d 2>/dev/null || docker-compose up -d 2>/dev/null || {
        echo "[!] Docker Compose failed. Troubleshooting:"
        echo "    - Check if Docker is running: sudo systemctl start docker"
        echo "    - Run manually: docker run -d -p 9090:9090 prom/prometheus"
        echo "    - Run manually: docker run -d -p 3000:3000 grafana/grafana"
    }
else
    echo "[!] Docker not found. Install Docker or run Prometheus/Grafana manually:"
    echo "    prometheus --config.file='Monitoring dan Logging/2.prometheus.yml' &"
    echo "    grafana-server &"
fi

cd "$PROJECT_ROOT"
echo "[Step 5/6] ✓ Monitoring stack started."
echo "    Prometheus: http://localhost:9090"
echo "    Grafana:    http://localhost:3000 (admin/admin)"

# ---------------------------------------------------------------
# Step 6: Generate Test Traffic
# ---------------------------------------------------------------
echo ""
echo "[Step 6/6] Sending test inference requests..."
sleep 3
python "Monitoring dan Logging/inference_test.py" --count 20 --delay 0.3

# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
echo ""
echo "============================================================"
echo "  ✓ Pipeline execution complete!"
echo "============================================================"
echo ""
echo "  Services running:"
echo "    - Flask inference server: http://localhost:5001 (PID: $SERVE_PID)"
echo "    - Prometheus exporter:    http://localhost:8000 (PID: $EXPORTER_PID)"
echo "    - Prometheus:             http://localhost:9090"
echo "    - Grafana:                http://localhost:3000 (admin/admin)"
echo ""
echo "  To stop all services:"
echo "    kill $SERVE_PID $EXPORTER_PID"
echo "    cd 'Monitoring dan Logging' && docker compose down"
echo ""
echo "  To view MLflow UI:"
echo "    mlflow ui --port 5000"
echo ""
echo "  To run continuous traffic:"
echo "    python 'Monitoring dan Logging/inference_test.py' --continuous"
echo ""
echo "  Screenshot naming conventions:"
echo "    1.rules_latency           - Prometheus latency alert rule"
echo "    2.notifikasi_email        - Email notification setup"
echo "    3.grafana_dashboard       - Grafana dashboard overview"
echo "    4.prometheus_targets      - Prometheus targets page"
echo "    5.mlflow_experiments      - MLflow experiment tracking"
echo "    6.mlflow_artifacts        - MLflow artifact logging"
echo "    7.inference_results       - Inference test results"
echo "    8.docker_build            - Docker image build"
echo "    9.dagshub_tracking        - DagsHub remote tracking"
echo "    10.ci_workflow            - GitHub Actions CI run"
echo "============================================================"

# Keep script alive to maintain background processes
echo ""
echo "Press Ctrl+C to stop all services..."
wait
