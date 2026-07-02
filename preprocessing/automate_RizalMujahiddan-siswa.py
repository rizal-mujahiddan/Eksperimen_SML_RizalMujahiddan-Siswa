"""
automate_RizalMujahiddan-siswa.py
==================================
Automated preprocessing pipeline for Melbourne Housing dataset.
Converts the experimental notebook preprocessing steps into
reproducible functions that return train-ready data.

Steps (mirroring the notebook):
1. Load raw CSV
2. Filter invalid Propertycount rows (#N/A)
3. Cast Propertycount to Int64
4. Drop rows with null Price (target)
5. Drop high-null columns: BuildingArea, YearBuilt, Lattitude, Longtitude
6. Impute remaining numeric nulls with median
7. Drop non-feature columns: Suburb, Address, SellerG, Date, CouncilArea
8. Encode categorical features: Type, Method, Regionname
9. Split into train/test
10. Save preprocessed data
"""

import os
import argparse

import polars as pl
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------
def load_data(filepath: str) -> pl.DataFrame:
    """Load Melbourne housing CSV and return a Polars DataFrame."""
    df = pl.read_csv(filepath, infer_schema_length=None)
    print(f"[load_data] Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# 2-3. Initial Cleaning
# ---------------------------------------------------------------------------
def initial_cleaning(df: pl.DataFrame) -> pl.DataFrame:
    """
    - Filter out rows where Propertycount == '#N/A'
    - Cast Propertycount to Int64
    """
    df = df.filter(pl.col("Propertycount") != "#N/A")
    df = df.with_columns([pl.col("Propertycount").cast(pl.Int64)])
    print(f"[initial_cleaning] After filtering: {df.shape[0]} rows")
    return df


# ---------------------------------------------------------------------------
# 4. Drop Null Target
# ---------------------------------------------------------------------------
def drop_null_target(df: pl.DataFrame, target: str = "Price") -> pl.DataFrame:
    """Drop rows where the target column is null."""
    df = df.drop_nulls(subset=[pl.col(target)])
    print(f"[drop_null_target] After dropping null '{target}': {df.shape[0]} rows")
    return df


# ---------------------------------------------------------------------------
# 5. Drop High-Null Columns
# ---------------------------------------------------------------------------
HIGH_NULL_COLS = ["BuildingArea", "YearBuilt", "Lattitude", "Longtitude"]


def drop_high_null_columns(
    df: pl.DataFrame, columns: list[str] | None = None
) -> pl.DataFrame:
    """Drop columns with a high percentage of missing values."""
    cols = columns or HIGH_NULL_COLS
    df = df.drop([pl.col(c) for c in cols if c in df.columns])
    print(f"[drop_high_null_columns] Dropped {cols}. Shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# 6. Impute Missing Values
# ---------------------------------------------------------------------------
def impute_missing(df: pl.DataFrame) -> pl.DataFrame:
    """Fill remaining numeric nulls with the column median."""
    numeric_cols = [
        c for c in df.columns if df[c].dtype in (pl.Float64, pl.Int64, pl.Float32, pl.Int32)
    ]
    for col in numeric_cols:
        median_val = df[col].median()
        if median_val is not None:
            df = df.with_columns(pl.col(col).fill_null(median_val))

    remaining_nulls = df.null_count().sum_horizontal()[0]
    print(f"[impute_missing] Remaining nulls after imputation: {remaining_nulls}")
    return df


# ---------------------------------------------------------------------------
# 7. Drop Non-Feature Columns
# ---------------------------------------------------------------------------
NON_FEATURE_COLS = ["Suburb", "Address", "SellerG", "Date", "CouncilArea"]


def drop_non_features(
    df: pl.DataFrame, columns: list[str] | None = None
) -> pl.DataFrame:
    """Drop identifier / text columns that are not useful for modelling."""
    cols = columns or NON_FEATURE_COLS
    df = df.drop([pl.col(c) for c in cols if c in df.columns])
    print(f"[drop_non_features] Dropped {cols}. Shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# 8. Encode Categoricals
# ---------------------------------------------------------------------------
CATEGORICAL_COLS = ["Type", "Method", "Regionname"]


def encode_categoricals(
    df: pl.DataFrame, columns: list[str] | None = None
) -> tuple[pl.DataFrame, dict[str, LabelEncoder]]:
    """
    Label-encode categorical columns.
    Returns the transformed DataFrame and a dict of fitted encoders.
    """
    cols = columns or CATEGORICAL_COLS
    encoders: dict[str, LabelEncoder] = {}

    pandas_df = df.to_pandas()
    for col in cols:
        if col not in pandas_df.columns:
            continue
        # Fill any remaining string nulls
        pandas_df[col] = pandas_df[col].fillna("Unknown")
        le = LabelEncoder()
        pandas_df[col] = le.fit_transform(pandas_df[col].astype(str))
        encoders[col] = le

    df = pl.from_pandas(pandas_df)
    print(f"[encode_categoricals] Encoded columns: {list(encoders.keys())}")
    return df, encoders


# ---------------------------------------------------------------------------
# 9. Train/Test Split
# ---------------------------------------------------------------------------
def split_data(
    df: pl.DataFrame,
    target: str = "Price",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Split into X_train, X_test, y_train, y_test (pandas DataFrames)."""
    pandas_df = df.to_pandas()
    X = pandas_df.drop(columns=[target])
    y = pandas_df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(
        f"[split_data] Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows"
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 10. Save Preprocessed Data
# ---------------------------------------------------------------------------
def save_preprocessed(X_train, X_test, y_train, y_test, output_dir: str):
    """Save train/test splits as CSV files."""
    os.makedirs(output_dir, exist_ok=True)

    import pandas as pd

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"[save_preprocessed] Saved to {train_path} and {test_path}")
    return train_path, test_path


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------
def run_preprocessing(raw_csv: str, output_dir: str):
    """
    Execute the full preprocessing pipeline end-to-end.
    Returns X_train, X_test, y_train, y_test, encoders.
    """
    print("=" * 60)
    print("  Melbourne Housing - Automated Preprocessing Pipeline")
    print("=" * 60)

    df = load_data(raw_csv)
    df = initial_cleaning(df)
    df = drop_null_target(df)
    df = drop_high_null_columns(df)
    df = impute_missing(df)
    df = drop_non_features(df)
    df, encoders = encode_categoricals(df)

    X_train, X_test, y_train, y_test = split_data(df)
    save_preprocessed(X_train, X_test, y_train, y_test, output_dir)

    print("=" * 60)
    print("  Preprocessing complete!")
    print(f"  Features: {list(X_train.columns)}")
    print(f"  Target: Price")
    print("=" * 60)

    return X_train, X_test, y_train, y_test, encoders


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Automated preprocessing for Melbourne Housing dataset"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "Melbourne_housing_FULL.csv"),
        help="Path to the raw Melbourne_housing_FULL.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "Melbourne_housing_preprocessing"),
        help="Output directory for preprocessed data",
    )
    args = parser.parse_args()

    run_preprocessing(args.input, args.output)
