"""
modelling_tuning.py
====================
Kriteria 2 - Skilled/Advanced:
  - Hyperparameter tuning with GridSearchCV
  - Manual logging (NOT autolog) with same metrics as autolog
  - DagsHub integration for online MLflow tracking (Advanced)
  - Additional artifacts beyond autolog: confusion-matrix-style residual plot,
    feature importance chart, and prediction distribution CSV

Usage:
    # Local MLflow (Skilled):
    python modelling_tuning.py

    # With DagsHub (Advanced) - set env vars first:
    MLFLOW_TRACKING_URI=https://dagshub.com/<user>/<repo>.mlflow \
    MLFLOW_TRACKING_USERNAME=<username> \
    MLFLOW_TRACKING_PASSWORD=<token> \
    python modelling_tuning.py --dagshub
"""

import argparse
import json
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
    mean_absolute_percentage_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score,
    max_error,
    explained_variance_score,
    median_absolute_error,
)
from sklearn.model_selection import GridSearchCV

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSING_DIR = os.path.join(
    SCRIPT_DIR, "..", "preprocessing", "Melbourne_housing_preprocessing"
)
EXPERIMENT_NAME = "Melbourne-Housing-TuningModel"
ARTIFACT_DIR = os.path.join(SCRIPT_DIR, "artifacts_temp")


def load_preprocessed_data():
    """Load train and test CSVs from the preprocessing output."""
    train_path = os.path.join(PREPROCESSING_DIR, "train.csv")
    test_path = os.path.join(PREPROCESSING_DIR, "test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("[!] Preprocessed data not found. Running preprocessing first...")
        sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "preprocessing"))
        from importlib import import_module

        automate = import_module("automate_RizalMujahiddan-siswa")
        raw_csv = os.path.join(SCRIPT_DIR, "..", "Melbourne_housing_FULL.csv")
        automate.run_preprocessing(raw_csv, PREPROCESSING_DIR)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"[load_data] Train: {train_df.shape} | Test: {test_df.shape}")
    return train_df, test_df


# ---------------------------------------------------------------------------
# Artifact Generators (Advanced: 2+ extra artifacts beyond autolog)
# ---------------------------------------------------------------------------
def create_feature_importance_plot(model, feature_names, save_path):
    """Create and save a feature importance bar chart."""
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
    ax.set_title("Random Forest - Feature Importance")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [artifact] Feature importance plot saved: {save_path}")


def create_residual_plot(y_test, y_pred, save_path):
    """Create and save a residual analysis plot."""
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


def create_actual_vs_predicted_plot(y_test, y_pred, save_path):
    """Create and save actual vs predicted scatter plot."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color="#8172B3")

    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1, label="Perfect Prediction")

    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Actual vs Predicted Price")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [artifact] Actual vs Predicted plot saved: {save_path}")


def save_predictions_csv(y_test, y_pred, save_path):
    """Save prediction comparison as CSV artifact."""
    pred_df = pd.DataFrame(
        {
            "actual_price": y_test.values,
            "predicted_price": y_pred,
            "residual": y_test.values - y_pred,
            "abs_error": np.abs(y_test.values - y_pred),
        }
    )
    pred_df.to_csv(save_path, index=False)
    print(f"  [artifact] Predictions CSV saved: {save_path}")


# ---------------------------------------------------------------------------
# Training with Hyperparameter Tuning + Manual Logging
# ---------------------------------------------------------------------------
def train_with_tuning(use_dagshub: bool = False):
    """
    Train RandomForestRegressor with GridSearchCV.
    Uses MANUAL logging (not autolog) to satisfy Skilled/Advanced criteria.
    """

    # --- DagsHub setup (Advanced) ---
    if use_dagshub:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
            print(f"[DagsHub] Tracking URI: {tracking_uri}")
        else:
            print("[!] MLFLOW_TRACKING_URI not set. Using local tracking.")

    train_df, test_df = load_preprocessed_data()

    TARGET = "Price"
    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]
    feature_names = list(X_train.columns)

    # Set experiment
    mlflow.set_experiment(EXPERIMENT_NAME)

    # --- Hyperparameter Grid ---
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [10, 15, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    print(f"\n{'='*60}")
    print(f"  Hyperparameter Tuning - GridSearchCV")
    print(f"  Grid combinations: {2*3*2*2} = 24")
    print(f"{'='*60}\n")

    # GridSearchCV
    base_model = RandomForestRegressor(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        scoring="neg_mean_squared_error",
        verbose=1,
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    y_pred = best_model.predict(X_test)

    print(f"\n  Best Parameters: {best_params}")

    # --- Create artifact directory ---
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    # --- MANUAL LOGGING (not autolog) ---
    with mlflow.start_run(run_name="RandomForest_Tuned_ManualLog") as run:
        print(f"\n{'='*60}")
        print(f"  MLflow Run: {run.info.run_id}")
        print(f"  Manual Logging (Skilled/Advanced)")
        print(f"{'='*60}\n")

        # ===== Log Parameters (same as autolog would) =====
        mlflow.log_params(best_params)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("n_jobs", -1)
        mlflow.log_param("cv_folds", 3)
        mlflow.log_param("scoring", "neg_mean_squared_error")

        # ===== Log Metrics (same as autolog + extras) =====
        # -- Metrics that autolog would capture --
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        mlflow.log_metric("mae", mae)
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2_score", r2)

        # -- Additional metrics beyond autolog --
        mape = mean_absolute_percentage_error(y_test, y_pred)
        max_err = max_error(y_test, y_pred)
        evs = explained_variance_score(y_test, y_pred)
        med_ae = median_absolute_error(y_test, y_pred)

        mlflow.log_metric("mape", mape)
        mlflow.log_metric("max_error", max_err)
        mlflow.log_metric("explained_variance_score", evs)
        mlflow.log_metric("median_absolute_error", med_ae)

        # -- Training set metrics --
        y_train_pred = best_model.predict(X_train)
        train_r2 = r2_score(y_train, y_train_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        mlflow.log_metric("training_r2_score", train_r2)
        mlflow.log_metric("training_mae", train_mae)

        # -- Best CV score --
        mlflow.log_metric("best_cv_score", -grid_search.best_score_)

        print(f"  MAE:    {mae:,.2f}")
        print(f"  MSE:    {mse:,.2f}")
        print(f"  RMSE:   {rmse:,.2f}")
        print(f"  R²:     {r2:.4f}")
        print(f"  MAPE:   {mape:.4f}")
        print(f"  MaxErr: {max_err:,.2f}")
        print(f"  EVS:    {evs:.4f}")
        print(f"  MedAE:  {med_ae:,.2f}")

        # ===== Log Model (same as autolog would) =====
        mlflow.sklearn.log_model(
            best_model,
            "random_forest_model",
            registered_model_name="Melbourne-Housing-RF-Tuned",
        )

        # ===== Log Tags =====
        mlflow.set_tag("model_type", "RandomForestRegressor")
        mlflow.set_tag("tuning_method", "GridSearchCV")
        mlflow.set_tag("dataset", "Melbourne Housing")
        mlflow.set_tag("author", "RizalMujahiddan")

        # ===== EXTRA ARTIFACTS (Advanced: 2+ beyond autolog) =====

        # Artifact 1: Feature Importance Plot
        fi_path = os.path.join(ARTIFACT_DIR, "feature_importance.png")
        create_feature_importance_plot(best_model, feature_names, fi_path)
        mlflow.log_artifact(fi_path, "plots")

        # Artifact 2: Residual Analysis Plot
        res_path = os.path.join(ARTIFACT_DIR, "residual_analysis.png")
        create_residual_plot(y_test, y_pred, res_path)
        mlflow.log_artifact(res_path, "plots")

        # Artifact 3: Actual vs Predicted Plot
        avp_path = os.path.join(ARTIFACT_DIR, "actual_vs_predicted.png")
        create_actual_vs_predicted_plot(y_test, y_pred, avp_path)
        mlflow.log_artifact(avp_path, "plots")

        # Artifact 4: Prediction Results CSV
        pred_path = os.path.join(ARTIFACT_DIR, "predictions.csv")
        save_predictions_csv(y_test, y_pred, pred_path)
        mlflow.log_artifact(pred_path, "data")

        # Artifact 5: Grid Search Results
        gs_results = pd.DataFrame(grid_search.cv_results_)
        gs_path = os.path.join(ARTIFACT_DIR, "grid_search_results.csv")
        gs_results.to_csv(gs_path, index=False)
        mlflow.log_artifact(gs_path, "data")
        print(f"  [artifact] Grid search results saved: {gs_path}")

        # Artifact 6: Model summary JSON
        summary = {
            "model_type": "RandomForestRegressor",
            "best_params": best_params,
            "metrics": {
                "mae": mae,
                "mse": mse,
                "rmse": rmse,
                "r2_score": r2,
                "mape": mape,
                "max_error": max_err,
                "explained_variance_score": evs,
                "median_absolute_error": med_ae,
                "training_r2": train_r2,
                "training_mae": train_mae,
            },
            "dataset": "Melbourne Housing",
            "features": feature_names,
            "train_size": len(X_train),
            "test_size": len(X_test),
        }
        summary_path = os.path.join(ARTIFACT_DIR, "model_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        mlflow.log_artifact(summary_path, "metadata")
        print(f"  [artifact] Model summary saved: {summary_path}")

        print(f"\n{'='*60}")
        print(f"  All metrics and 6 artifacts logged to MLflow")
        print(f"  Run ID: {run.info.run_id}")
        print(f"{'='*60}\n")

    return best_model, best_params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model training with tuning")
    parser.add_argument(
        "--dagshub",
        action="store_true",
        help="Use DagsHub for remote MLflow tracking (set env vars first)",
    )
    args = parser.parse_args()

    train_with_tuning(use_dagshub=args.dagshub)
