"""
modelling.py
============
Kriteria 2 - Basic: Train a Scikit-Learn model using MANUAL MLflow logging.
Uses the preprocessed Melbourne Housing dataset to predict house Price.

Chain of Thought:
  1. Load preprocessed train/test CSVs
  2. Train RandomForestRegressor with fixed hyperparameters
  3. MANUALLY log params, metrics (rmse, mae, r2), and the model artifact
  4. Save two extra artifacts: feature_importance.png & residuals.png
  5. All logging uses mlflow.log_metric / mlflow.log_param (NOT autolog)

Usage:
    python modelling.py
"""

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSING_DIR = os.path.join(
    SCRIPT_DIR, "..", "preprocessing", "Melbourne_housing_preprocessing"
)
EXPERIMENT_NAME = "Melbourne-Housing-BasicModel"
ARTIFACT_DIR = os.path.join(SCRIPT_DIR, "artifacts_temp")


def load_preprocessed_data():
    """Load train and test CSVs from the preprocessing output."""
    train_path = os.path.join(PREPROCESSING_DIR, "train.csv")
    test_path = os.path.join(PREPROCESSING_DIR, "test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("[!] Preprocessed data not found. Running preprocessing first...")
        sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "preprocessing"))
        # Use importlib to handle hyphenated module name
        from importlib import import_module
        automate = import_module("automate_RizalMujahiddan-siswa")
        raw_csv = os.path.join(SCRIPT_DIR, "..", "Melbourne_housing_FULL.csv")
        automate.run_preprocessing(raw_csv, PREPROCESSING_DIR)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"[load_data] Train: {train_df.shape} | Test: {test_df.shape}")
    return train_df, test_df


def create_feature_importance_plot(model, feature_names, save_path):
    """Create and save feature importance bar chart (extra artifact 1)."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        range(len(importances)),
        importances[indices],
        color="#4C72B0",
        edgecolor="white",
    )
    ax.set_yticks(range(len(importances)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel("Feature Importance")
    ax.set_title("Random Forest - Feature Importance (Basic Model)")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [artifact] Feature importance plot saved: {save_path}")


def create_residual_plot(y_test, y_pred, save_path):
    """Create and save residual analysis plot (extra artifact 2)."""
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=10, color="#DD8452")
    axes[0].axhline(y=0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Predicted Price")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs Predicted")

    # Residual Distribution
    axes[1].hist(residuals, bins=50, color="#55A868", edgecolor="white", alpha=0.8)
    axes[1].axvline(x=0, color="red", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Residual Value")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [artifact] Residual plot saved: {save_path}")


def train_basic_model():
    """
    Train RandomForestRegressor with MANUAL MLflow logging (Basic criteria).

    FIX: The original used mlflow.sklearn.autolog() which does NOT satisfy
    the assignment requirement for manual logging. This version uses only
    mlflow.log_metric(), mlflow.log_param(), and mlflow.log_artifact().
    """

    train_df, test_df = load_preprocessed_data()

    TARGET = "Price"
    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]
    feature_names = list(X_train.columns)

    # Set MLflow experiment
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Create artifact directory
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    # =====================================================================
    # MANUAL LOGGING — NO autolog
    # =====================================================================
    with mlflow.start_run(run_name="RandomForest_Basic_ManualLog") as run:
        print(f"\n{'='*60}")
        print(f"  MLflow Run: {run.info.run_id}")
        print(f"  Experiment: {EXPERIMENT_NAME}")
        print(f"  Logging Mode: MANUAL (not autolog)")
        print(f"{'='*60}\n")

        # ----- Log Parameters -----
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 15)
        mlflow.log_param("min_samples_split", 5)
        mlflow.log_param("min_samples_leaf", 2)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("n_jobs", -1)

        # ----- Train model -----
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        # ----- Predictions -----
        y_pred = model.predict(X_test)

        # ----- Calculate and Log Metrics (manually) -----
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mse", mse)

        print(f"  MAE:  {mae:,.2f}")
        print(f"  MSE:  {mse:,.2f}")
        print(f"  RMSE: {rmse:,.2f}")
        print(f"  R²:   {r2:.4f}")

        # ----- Log Model Artifact -----
        mlflow.sklearn.log_model(
            model,
            "random_forest_model",
            registered_model_name="Melbourne-Housing-RF-Basic",
        )

        # ----- Log Tags -----
        mlflow.set_tag("model_type", "RandomForestRegressor")
        mlflow.set_tag("logging_mode", "manual")
        mlflow.set_tag("dataset", "Melbourne Housing")
        mlflow.set_tag("author", "RizalMujahiddan")

        # ----- Extra Artifact 1: Feature Importance Plot -----
        fi_path = os.path.join(ARTIFACT_DIR, "feature_importance.png")
        create_feature_importance_plot(model, feature_names, fi_path)
        mlflow.log_artifact(fi_path, "plots")

        # ----- Extra Artifact 2: Residual Plot -----
        res_path = os.path.join(ARTIFACT_DIR, "residuals.png")
        create_residual_plot(y_test, y_pred, res_path)
        mlflow.log_artifact(res_path, "plots")

        print(f"\n{'='*60}")
        print(f"  Model + 2 extra artifacts logged to MLflow (MANUAL)")
        print(f"  Run ID: {run.info.run_id}")
        print(f"{'='*60}\n")

    return model


if __name__ == "__main__":
    train_basic_model()
