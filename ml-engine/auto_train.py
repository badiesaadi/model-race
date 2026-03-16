#!/usr/bin/env python3
"""
auto_train.py - The Auto-ML Engine for Model-Race
Handles: preprocessing, task inference, concurrent model training, JSON output
"""

import sys
import json
import time
import warnings
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, r2_score

warnings.filterwarnings("ignore")


def infer_task_type(series: pd.Series, threshold: int = 15) -> str:
    """Infer whether the target column is for Classification or Regression."""
    # Non-numeric => Classification
    if series.dtype == object or series.dtype.name == "category":
        return "Classification"
    unique_vals = series.nunique()
    total_vals = len(series.dropna())
    # Few unique discrete integers relative to total => Classification
    if unique_vals <= threshold and series.dtype in [np.int32, np.int64, int]:
        return "Classification"
    # Float or high-cardinality integer => Regression
    return "Regression"


def build_preprocessor(X: pd.DataFrame):
    """Build a ColumnTransformer for numerical + categorical features."""
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    transformers = []

    if num_cols:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", numeric_pipeline, num_cols))

    if cat_cols:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", categorical_pipeline, cat_cols))

    if not transformers:
        raise ValueError("Dataset has no usable numerical or categorical features.")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor


def count_missing(df: pd.DataFrame) -> int:
    return int(df.isnull().sum().sum())


def train_model(name: str, model, X_train, X_test, y_train, y_test, task_type: str):
    """Train a single model and return its results dict."""
    start = time.time()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    elapsed_ms = round((time.time() - start) * 1000, 2)

    if task_type == "Classification":
        score = round(float(accuracy_score(y_test, preds)), 4)
        metric = "Accuracy"
    else:
        score = round(float(r2_score(y_test, preds)), 4)
        metric = "R² Score"

    return {
        "name": name,
        "score": score,
        "executionTime": elapsed_ms,
        "metric": metric,
    }


def get_models(task_type: str) -> dict:
    if task_type == "Classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "SVC": SVC(kernel="rbf", random_state=42),
        }
    else:
        return {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "SVR": SVR(kernel="rbf"),
        }


def main():
    if len(sys.argv) < 3:
        print(json.dumps({"error": "Usage: auto_train.py <csv_path> <target_column>"}))
        sys.exit(1)

    csv_path = sys.argv[1]
    target_col = sys.argv[2]

    try:
        # --- Load ---
        df = pd.read_csv(csv_path, low_memory=False)

        if df.empty:
            raise ValueError("The uploaded CSV is empty.")

        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found. Available: {list(df.columns)}")

        row_count = len(df)
        col_count = len(df.columns)
        missing_before = count_missing(df)

        # --- Separate features & target ---
        X = df.drop(columns=[target_col])
        y = df[target_col].copy()

        # Drop rows where target is missing
        valid_mask = y.notna()
        X = X[valid_mask]
        y = y[valid_mask]

        if len(y) < 20:
            raise ValueError("Insufficient data: need at least 20 valid rows after removing missing targets.")

        # --- Task Inference ---
        task_type = infer_task_type(y)
        metric_name = "Accuracy" if task_type == "Classification" else "R² Score"

        # --- Encode target for Classification ---
        if task_type == "Classification":
            le = LabelEncoder()
            y = le.fit_transform(y.astype(str))

        # --- Drop columns with > 80% missing ---
        threshold = 0.8
        X = X.loc[:, X.isnull().mean() < threshold]

        # --- Drop ID-like columns (all unique strings) ---
        for col in X.select_dtypes(include="object").columns:
            if X[col].nunique() / len(X) > 0.95:
                X = X.drop(columns=[col])

        if X.empty:
            raise ValueError("No usable feature columns remain after preprocessing.")

        feature_count = len(X.columns)
        missing_filled = count_missing(X)  # remaining missings will be imputed

        # --- Preprocessor ---
        preprocessor = build_preprocessor(X)

        # --- Train/Test Split ---
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        X_train = preprocessor.fit_transform(X_train_raw)
        X_test = preprocessor.transform(X_test_raw)

        # --- Models ---
        models = get_models(task_type)

        # --- Concurrent Training ---
        results = []
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(
                    train_model,
                    name, model,
                    X_train, X_test,
                    y_train, y_test,
                    task_type
                ): name
                for name, model in models.items()
            }
            for future in as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    model_name = futures[future]
                    results.append({
                        "name": model_name,
                        "score": 0.0,
                        "executionTime": 0,
                        "metric": metric_name,
                        "error": str(e),
                    })

        # --- Rank by score descending ---
        results.sort(key=lambda x: x["score"], reverse=True)
        for i, r in enumerate(results):
            r["rank"] = i + 1

        winner = results[0]["name"]

        output = {
            "success": True,
            "taskType": task_type,
            "metric": metric_name,
            "winner": winner,
            "rowCount": row_count,
            "columnCount": col_count,
            "featureCount": feature_count,
            "missingValuesFilled": missing_before,
            "models": results,
        }

        print(json.dumps(output))

    except Exception as e:
        err_output = {
            "success": False,
            "error": str(e),
            "trace": traceback.format_exc(),
        }
        print(json.dumps(err_output))
        sys.exit(1)


if __name__ == "__main__":
    main()
