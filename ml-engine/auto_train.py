#!/usr/bin/env python3
"""auto_train.py v2 - Enhanced Auto-ML Engine"""

import sys
import json
import time
import warnings
import traceback
import base64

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
from sklearn.metrics import accuracy_score, r2_score, confusion_matrix
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore")

def infer_task_type(series, threshold=15):
    if series.dtype == object or series.dtype.name == "category":
        return "Classification"
    if series.nunique() <= threshold and series.dtype in [np.int32, np.int64, int]:
        return "Classification"
    return "Regression"

def build_preprocessor(X):
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols))
    if not transformers:
        raise ValueError("No usable features found.")
    return ColumnTransformer(transformers=transformers, remainder="drop")

def compute_eda(df, target_col):
    num_df = df.select_dtypes(include="number")
    missing = df.isnull().sum()
    missing_info = [{"column": col, "missing": int(missing[col]), "pct": round(float(missing[col]/len(df)*100),1)} for col in df.columns if missing[col]>0]
    numeric_stats = []
    for col in num_df.columns:
        s = df[col].dropna()
        if len(s)==0: continue
        numeric_stats.append({"column": col, "mean": round(float(s.mean()),4), "median": round(float(s.median()),4), "std": round(float(s.std()),4), "min": round(float(s.min()),4), "max": round(float(s.max()),4)})
    top_correlations = []
    if target_col in num_df.columns and len(num_df.columns)>1:
        corr = num_df.corr()[target_col].drop(target_col, errors="ignore")
        for feat in corr.abs().sort_values(ascending=False).head(10).index:
            top_correlations.append({"feature": feat, "correlation": round(float(corr[feat]),4)})
    return {
        "missingValues": missing_info,
        "numericStats": numeric_stats,
        "topCorrelations": top_correlations,
        "dtypeSummary": {"numeric": int(len(num_df.columns)), "categorical": int(len(df.select_dtypes(include=["object","category"]).columns)), "total": int(len(df.columns))}
    }

def get_hyperparams(name, model):
    try:
        p = model.get_params()
        if "Logistic" in name: return {"C": p.get("C"), "max_iter": p.get("max_iter"), "solver": p.get("solver")}
        if "Random Forest" in name: return {"n_estimators": p.get("n_estimators"), "max_depth": str(p.get("max_depth")), "min_samples_split": p.get("min_samples_split")}
        if name in ["SVC","SVR"]: return {"kernel": p.get("kernel"), "C": p.get("C"), "gamma": str(p.get("gamma"))}
        if "Linear" in name: return {"fit_intercept": p.get("fit_intercept")}
    except: pass
    return {}

def train_model(name, model, X_train, X_test, y_train, y_test, task_type, label_classes=None):
    start = time.time()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    elapsed_ms = round((time.time()-start)*1000, 2)
    if task_type == "Classification":
        score = round(float(accuracy_score(y_test, preds)), 4)
        cm = confusion_matrix(y_test, preds)
        cm_data = {"matrix": cm.tolist(), "labels": [str(c) for c in (label_classes if label_classes is not None else sorted(set(y_test)))]}
    else:
        score = round(float(r2_score(y_test, preds)), 4)
        cm_data = None
    return {"name": name, "score": score, "executionTime": elapsed_ms, "metric": "Accuracy" if task_type=="Classification" else "R² Score", "hyperparams": get_hyperparams(name, model), "confusionMatrix": cm_data}

def get_models(task_type):
    if task_type == "Classification":
        return {"Logistic Regression": LogisticRegression(max_iter=1000, random_state=42), "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42), "SVC": SVC(kernel="rbf", random_state=42)}
    return {"Linear Regression": LinearRegression(), "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42), "SVR": SVR(kernel="rbf")}

def main():
    if len(sys.argv) < 3:
        print(json.dumps({"error": "Usage: auto_train.py <csv_path> <target_column>"})); sys.exit(1)
    csv_path, target_col = sys.argv[1], sys.argv[2]
    try:
        df = pd.read_csv(csv_path, low_memory=False)
        if df.empty: raise ValueError("CSV is empty.")
        if target_col not in df.columns: raise ValueError(f"Target '{target_col}' not found.")
        row_count, col_count = len(df), len(df.columns)
        missing_before = int(df.isnull().sum().sum())
        eda = compute_eda(df, target_col)
        X = df.drop(columns=[target_col])
        y = df[target_col].copy()
        valid_mask = y.notna()
        X, y = X[valid_mask], y[valid_mask]
        if len(y) < 20: raise ValueError("Need at least 20 valid rows.")
        task_type = infer_task_type(y)
        label_classes = None
        if task_type == "Classification":
            le = LabelEncoder()
            le.fit(y.astype(str))
            label_classes = list(le.classes_)
            y = le.transform(y.astype(str))
        X = X.loc[:, X.isnull().mean() < 0.8]
        for col in X.select_dtypes(include="object").columns:
            if X[col].nunique()/len(X) > 0.95: X = X.drop(columns=[col])
        if X.empty: raise ValueError("No usable features remain.")
        feature_count = len(X.columns)
        preprocessor = build_preprocessor(X)
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train = preprocessor.fit_transform(X_train_raw)
        X_test = preprocessor.transform(X_test_raw)
        # Preprocessed CSV export
        preprocessed_b64 = None
        try:
            X_clean = X.copy()
            num_cols = X.select_dtypes(include="number").columns.tolist()
            cat_cols = X.select_dtypes(include=["object","category"]).columns.tolist()
            for col in num_cols: X_clean[col] = X_clean[col].fillna(X_clean[col].median())
            for col in cat_cols: X_clean[col] = X_clean[col].fillna(X_clean[col].mode()[0] if len(X_clean[col].mode())>0 else "unknown")
            X_clean[target_col] = df[target_col][valid_mask].values
            preprocessed_b64 = base64.b64encode(X_clean.to_csv(index=False).encode()).decode()
        except: pass
        models = get_models(task_type)
        results = []
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(train_model, name, model, X_train, X_test, y_train, y_test, task_type, label_classes): name for name, model in models.items()}
            for future in as_completed(futures):
                try: results.append(future.result())
                except Exception as e: results.append({"name": futures[future], "score": 0.0, "executionTime": 0, "metric": "Accuracy" if task_type=="Classification" else "R² Score", "error": str(e), "hyperparams": {}, "confusionMatrix": None})
        results.sort(key=lambda x: x["score"], reverse=True)
        for i,r in enumerate(results): r["rank"] = i+1
        print(json.dumps({"success": True, "taskType": task_type, "metric": "Accuracy" if task_type=="Classification" else "R² Score", "winner": results[0]["name"], "rowCount": row_count, "columnCount": col_count, "featureCount": feature_count, "missingValuesFilled": missing_before, "models": results, "eda": eda, "preprocessedCsvB64": preprocessed_b64}))
    except Exception as e:
        print(json.dumps({"success": False, "error": str(e), "trace": traceback.format_exc()})); sys.exit(1)

if __name__ == "__main__":
    main()
