#!/usr/bin/env python3
"""
engine.py  ─  Model-Race v4 | Masterclass Auto-ML Engine
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
New in v4  : Data Health Audit (pre-race quality inspection)
             Algorithm Justification strings
             Plain-English metric interpretations
             Trade-off analysis between models
             AI Production Recommendation
Streams : [LOG] lines → stderr  (Node.js → UI logs)
Emits   : single JSON blob → stdout
"""

import sys, json, time, warnings, traceback, base64, textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import scipy.stats as sp_stats

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    r2_score, mean_absolute_error, mean_squared_error,
)

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
def log(msg: str):
    print(f"[LOG] {msg}", file=sys.stderr, flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Custom TF-IDF wrapper
# ─────────────────────────────────────────────────────────────────────────────
class TextColumnTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, max_features: int = 100):
        self.max_features = max_features
        self.tfidf_ = None

    def _flatten(self, X):
        if hasattr(X, "iloc"):
            return X.iloc[:, 0].fillna("").astype(str)
        return pd.Series(X).fillna("").astype(str)

    def fit(self, X, y=None):
        self.tfidf_ = TfidfVectorizer(max_features=self.max_features)
        self.tfidf_.fit(self._flatten(X))
        return self

    def transform(self, X):
        return self.tfidf_.transform(self._flatten(X)).toarray()


# ─────────────────────────────────────────────────────────────────────────────
# Task inference
# ─────────────────────────────────────────────────────────────────────────────
def infer_task(series: pd.Series, threshold: int = 15) -> str:
    if series.dtype == object or series.dtype.name == "category":
        return "Classification"
    if series.nunique() <= threshold and series.dtype.kind in ("i", "u"):
        return "Classification"
    return "Regression"


# ─────────────────────────────────────────────────────────────────────────────
# ███  DATA HEALTH AUDIT  ███
# ─────────────────────────────────────────────────────────────────────────────
def compute_data_health(df: pd.DataFrame, target_col: str, task_type: str) -> dict:
    """
    Pre-race technical inspection. Returns:
      healthScore (0-100), issues list, skewness/kurtosis per numeric col,
      IQR outlier counts, class imbalance ratio (classification only).
    """
    n_rows, n_cols = len(df), len(df.columns)
    issues = []
    penalties = 0.0

    # ── 1. Missing values ─────────────────────────────────────────────────
    missing_pct = float(df.isnull().sum().sum()) / max(n_rows * n_cols, 1) * 100
    if missing_pct > 20:
        issues.append({
            "severity": "critical",
            "code": "HIGH_MISSING",
            "message": f"{missing_pct:.1f}% of all values are missing — imputation may introduce significant bias.",
        })
        penalties += 25
    elif missing_pct > 5:
        issues.append({
            "severity": "warning",
            "code": "MODERATE_MISSING",
            "message": f"{missing_pct:.1f}% missing values detected — median/mode imputation will be applied.",
        })
        penalties += 10

    # ── 2. Duplicate rows ─────────────────────────────────────────────────
    dup_count = int(df.duplicated().sum())
    dup_pct = dup_count / n_rows * 100
    if dup_pct > 10:
        issues.append({
            "severity": "critical",
            "code": "HIGH_DUPLICATES",
            "message": f"{dup_count} duplicate rows ({dup_pct:.1f}%) — this can inflate model performance metrics.",
        })
        penalties += 20
    elif dup_pct > 1:
        issues.append({
            "severity": "warning",
            "code": "SOME_DUPLICATES",
            "message": f"{dup_count} duplicate rows ({dup_pct:.1f}%) — minor data quality concern.",
        })
        penalties += 5

    # ── 3. Class imbalance (classification only) ──────────────────────────
    imbalance_ratio = None
    if task_type == "Classification" and target_col in df.columns:
        counts = df[target_col].value_counts()
        if len(counts) >= 2:
            imbalance_ratio = round(float(counts.iloc[0] / counts.iloc[-1]), 2)
            if imbalance_ratio > 10:
                issues.append({
                    "severity": "critical",
                    "code": "SEVERE_IMBALANCE",
                    "message": f"Target class imbalance ratio is {imbalance_ratio:.1f}:1 — SMOTE oversampling will be applied.",
                })
                penalties += 20
            elif imbalance_ratio > 3:
                issues.append({
                    "severity": "warning",
                    "code": "MODERATE_IMBALANCE",
                    "message": f"Target class imbalance ratio is {imbalance_ratio:.1f}:1 — consider balanced class weights.",
                })
                penalties += 8

    # ── 4. Small dataset ──────────────────────────────────────────────────
    if n_rows < 100:
        issues.append({
            "severity": "critical",
            "code": "TINY_DATASET",
            "message": f"Only {n_rows} rows — results may be unreliable. Consider collecting more data.",
        })
        penalties += 25
    elif n_rows < 500:
        issues.append({
            "severity": "warning",
            "code": "SMALL_DATASET",
            "message": f"{n_rows} rows is relatively small. Complex models like MLP may overfit.",
        })
        penalties += 10

    # ── 5. Skewness / Kurtosis / IQR outliers per numeric column ─────────
    num_df = df.select_dtypes(include="number")
    feature_stats = []
    total_outlier_pct = 0.0

    for col in num_df.columns[:15]:  # cap at 15 cols for speed
        s = num_df[col].dropna()
        if len(s) < 4:
            continue
        skew_val  = round(float(sp_stats.skew(s)), 3)
        kurt_val  = round(float(sp_stats.kurtosis(s)), 3)
        Q1, Q3    = float(s.quantile(0.25)), float(s.quantile(0.75))
        IQR       = Q3 - Q1
        fence_lo  = Q1 - 1.5 * IQR
        fence_hi  = Q3 + 1.5 * IQR
        n_outliers = int(((s < fence_lo) | (s > fence_hi)).sum())
        outlier_pct = round(n_outliers / len(s) * 100, 1)
        total_outlier_pct += outlier_pct

        severity = "ok"
        if abs(skew_val) > 2 or outlier_pct > 10:
            severity = "critical"
        elif abs(skew_val) > 1 or outlier_pct > 5:
            severity = "warning"

        feature_stats.append({
            "column":      col,
            "skewness":    skew_val,
            "kurtosis":    kurt_val,
            "q1":          round(Q1, 4),
            "q3":          round(Q3, 4),
            "iqr":         round(IQR, 4),
            "outlierCount": n_outliers,
            "outlierPct":  outlier_pct,
            "severity":    severity,
        })

    avg_outlier_pct = total_outlier_pct / max(len(feature_stats), 1)
    if avg_outlier_pct > 10:
        issues.append({
            "severity": "warning",
            "code": "HIGH_OUTLIERS",
            "message": f"Average {avg_outlier_pct:.1f}% outlier rate across numeric features — winsorization will be applied.",
        })
        penalties += 8

    # ── 6. Constant / near-constant columns ───────────────────────────────
    low_variance_cols = [c for c in num_df.columns if num_df[c].std() < 1e-9]
    if low_variance_cols:
        issues.append({
            "severity": "warning",
            "code": "ZERO_VARIANCE",
            "message": f"Columns with zero variance detected: {low_variance_cols[:3]} — will be dropped.",
        })
        penalties += 5

    health_score = max(0, round(100 - penalties))
    grade = "A" if health_score >= 85 else "B" if health_score >= 70 else "C" if health_score >= 50 else "D"

    return {
        "healthScore":    health_score,
        "grade":          grade,
        "issues":         issues,
        "featureStats":   feature_stats,
        "duplicateCount": dup_count,
        "missingPct":     round(missing_pct, 2),
        "imbalanceRatio": imbalance_ratio,
        "rowCount":       n_rows,
        "columnCount":    n_cols,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ███  ALGORITHM JUSTIFICATIONS  ███
# ─────────────────────────────────────────────────────────────────────────────
MODEL_JUSTIFICATIONS = {
    "Logistic Regression": {
        "why": "Selected as the interpretable baseline. It models the log-odds of class membership via a linear decision boundary, making it highly explainable and computationally efficient.",
        "strengths": ["Fast to train", "Fully interpretable coefficients", "Low overfitting risk on small datasets"],
        "weaknesses": ["Cannot capture non-linear relationships", "Sensitive to correlated features"],
        "bestFor": "Linearly separable data or when interpretability is critical (e.g., medical, legal).",
        "complexity": "O(n·d) per iteration",
    },
    "Random Forest": {
        "why": "Selected for its ability to model complex non-linear interactions via ensemble of decision trees. Bootstrap aggregation (bagging) reduces variance without increasing bias.",
        "strengths": ["Handles non-linearity naturally", "Built-in feature importance", "Resistant to overfitting via bagging", "Robust to outliers"],
        "weaknesses": ["Slower inference on large models", "Less interpretable than linear models", "Memory-intensive"],
        "bestFor": "Tabular data with mixed feature types and moderate-to-large datasets.",
        "complexity": "O(n·d·log(n)·trees)",
    },
    "SVC": {
        "why": "Chosen for its ability to find the maximum-margin hyperplane in high-dimensional space using kernel trick. Excellent on small-to-medium datasets with clear class boundaries.",
        "strengths": ["Works well in high-dimensional spaces", "Effective with RBF kernel for non-linear data", "Robust to outliers near the margin"],
        "weaknesses": ["Does not scale well to large datasets (O(n²) memory)", "Sensitive to feature scaling", "No probabilistic output without calibration"],
        "bestFor": "Small-to-medium datasets (<10K rows) with non-linear decision boundaries.",
        "complexity": "O(n²) to O(n³) training",
    },
    "SVR": {
        "why": "Applies the SVM margin concept to regression using an ε-insensitive loss tube. Finds the function that deviates from targets by at most ε while remaining as flat as possible.",
        "strengths": ["Robust to outliers via ε-tube", "Handles non-linear regression via kernel", "Well-regularized"],
        "weaknesses": ["Slow on large datasets", "Requires feature scaling", "Hyperparameter-sensitive (C, ε, γ)"],
        "bestFor": "Non-linear regression on small-to-medium datasets.",
        "complexity": "O(n²) to O(n³) training",
    },
    "Linear Regression": {
        "why": "The foundational regression baseline. Uses OLS to minimise the sum of squared residuals, providing fully interpretable coefficients with each representing direct feature impact on the target.",
        "strengths": ["Perfectly interpretable", "Fastest training", "Low variance"],
        "weaknesses": ["Cannot model non-linearity", "Sensitive to multicollinearity", "Assumes homoscedastic residuals"],
        "bestFor": "Linearly correlated numerical targets where explainability is paramount.",
        "complexity": "O(n·d²) closed-form",
    },
    "MLP": {
        "why": "Deep Learning boss competitor. A multi-layer perceptron learns hierarchical feature representations via backpropagation. Unlocked because the dataset has ≥1,000 rows — enough to train it reliably.",
        "strengths": ["Universal function approximator", "Captures deep non-linear interactions", "Scales well with data"],
        "weaknesses": ["Requires more data to generalise", "Black-box — low interpretability", "Sensitive to hyperparameters and scaling"],
        "bestFor": "Large datasets (≥1K rows) with complex feature interactions.",
        "complexity": "O(n·d·H·layers) per epoch",
    },
}

def get_justification(model_name: str) -> dict:
    return MODEL_JUSTIFICATIONS.get(model_name, {
        "why": "A machine learning model selected to compete in this race.",
        "strengths": [], "weaknesses": [], "bestFor": "General purpose.", "complexity": "Varies",
    })


# ─────────────────────────────────────────────────────────────────────────────
# ███  PLAIN-ENGLISH METRIC INTERPRETATION  ███
# ─────────────────────────────────────────────────────────────────────────────
def interpret_metrics(metrics: dict, task_type: str, model_name: str, n_rows: int) -> dict:
    """Return plain-English interpretations for every metric."""
    out = {}
    if task_type == "Classification":
        acc = metrics.get("accuracy", 0)
        f1  = metrics.get("f1", 0)
        prec = metrics.get("precision", 0)
        rec  = metrics.get("recall", 0)
        auc  = metrics.get("roc_auc")

        # Accuracy
        if acc >= 0.95:
            acc_txt = f"Exceptional — {acc*100:.1f}% accuracy. Almost all predictions are correct. Verify this isn't the result of class imbalance."
        elif acc >= 0.85:
            acc_txt = f"Strong — {acc*100:.1f}% accuracy. The model correctly classifies the vast majority of samples."
        elif acc >= 0.70:
            acc_txt = f"Moderate — {acc*100:.1f}% accuracy. Useful but has notable room for improvement."
        else:
            acc_txt = f"Weak — {acc*100:.1f}% accuracy. The model struggles on this dataset; consider more data or feature engineering."
        out["accuracy"] = acc_txt

        # F1
        if f1 >= 0.90:
            f1_txt = f"Excellent F1 of {f1:.3f} — the model achieves high balance between precision and recall. Reliable for imbalanced classes."
        elif f1 >= 0.75:
            f1_txt = f"Good F1 of {f1:.3f} — reasonable precision/recall balance. Some false positives or negatives are present."
        elif f1 >= 0.60:
            f1_txt = f"Acceptable F1 of {f1:.3f} — the model makes meaningful predictions but misses a notable fraction of true positives."
        else:
            f1_txt = f"Low F1 of {f1:.3f} — poor precision/recall balance. Check for class imbalance or feature quality."
        out["f1"] = f1_txt

        # Precision vs Recall trade-off
        if abs(prec - rec) > 0.15:
            trade = f"Precision ({prec:.2f}) and Recall ({rec:.2f}) are unbalanced by {abs(prec-rec):.2f}. "
            if prec > rec:
                trade += "High precision means few false positives, but many true positives are missed. Consider lowering the classification threshold to boost recall."
            else:
                trade += "High recall means most true positives are caught, but at the cost of many false alarms. Consider raising the classification threshold."
            out["precisionRecallTradeoff"] = trade

        if auc is not None:
            if auc >= 0.90:
                out["rocAuc"] = f"Excellent AUC of {auc:.3f} — the model has strong discriminative power across all thresholds."
            elif auc >= 0.75:
                out["rocAuc"] = f"Good AUC of {auc:.3f} — the model separates classes reasonably well. Some overlap between distributions."
            elif auc >= 0.60:
                out["rocAuc"] = f"Marginal AUC of {auc:.3f} — barely better than random. The decision boundary is weak."
            else:
                out["rocAuc"] = f"Poor AUC of {auc:.3f} — close to random chance. The model may be inverted or fundamentally unsuitable."

    else:  # Regression
        r2   = metrics.get("r2", 0)
        mae  = metrics.get("mae", 0)
        rmse = metrics.get("rmse", 0)

        if r2 >= 0.90:
            r2_txt = f"Excellent R² of {r2:.3f} — the model explains {r2*100:.1f}% of variance in the target. Very strong predictive power."
        elif r2 >= 0.75:
            r2_txt = f"Good R² of {r2:.3f} — the model explains {r2*100:.1f}% of target variance. Solid fit with manageable unexplained variation."
        elif r2 >= 0.50:
            r2_txt = f"Moderate R² of {r2:.3f} — {r2*100:.1f}% variance explained. The model captures the main trend but misses nuances."
        elif r2 > 0:
            r2_txt = f"Weak R² of {r2:.3f} — only {r2*100:.1f}% of variance is explained. The target may have high inherent randomness or require non-linear features."
        else:
            r2_txt = f"Negative R² ({r2:.3f}) — the model performs worse than simply predicting the mean. Consider a different algorithm or feature set."
        out["r2"] = r2_txt

        out["mae"]  = f"On average, predictions deviate from the true value by {mae:.4f} units (MAE). This is an absolute, interpretable error in the target's original units."
        out["rmse"] = f"RMSE of {rmse:.4f} penalises large errors more heavily than MAE. A ratio of RMSE/MAE > 1.5 indicates large outlier errors."
        if mae > 0:
            ratio = rmse / mae
            if ratio > 1.5:
                out["rmseNote"] = f"RMSE/MAE ratio is {ratio:.2f} — suggests the model produces some large individual errors worth investigating."
            else:
                out["rmseNote"] = f"RMSE/MAE ratio is {ratio:.2f} — error distribution is relatively uniform with no dominant outlier predictions."

    return out


# ─────────────────────────────────────────────────────────────────────────────
# ███  TRADE-OFF ANALYSIS  ███
# ─────────────────────────────────────────────────────────────────────────────
def compute_tradeoffs(results: list, task_type: str) -> list:
    """For every non-winner, describe the accuracy vs speed trade-off vs the winner."""
    if len(results) < 2:
        return []
    winner = results[0]
    tradeoffs = []
    for r in results[1:]:
        score_diff = abs(winner["score"] - r["score"]) * 100
        time_winner = max(winner["executionTime"], 1)
        time_r      = max(r["executionTime"], 1)
        speed_ratio = time_r / time_winner if time_r > time_winner else time_winner / time_r
        faster_model = winner["name"] if time_winner < time_r else r["name"]
        slower_model = r["name"] if time_winner < time_r else winner["name"]

        if score_diff < 1:
            score_txt = f"nearly identical {task_type.lower()} performance (< 1% gap)"
        elif score_diff < 5:
            score_txt = f"{score_diff:.1f}% lower performance than {winner['name']}"
        else:
            score_txt = f"{score_diff:.1f}% lower performance than {winner['name']}"

        if speed_ratio > 3:
            speed_txt = f"{speed_ratio:.1f}× faster to train than {slower_model}"
        elif speed_ratio > 1.5:
            speed_txt = f"{speed_ratio:.1f}× faster to train than {slower_model}"
        else:
            speed_txt = f"similar training speed to {slower_model}"

        summary = f"{r['name']} shows {score_txt}, but {faster_model} is {speed_txt}."
        if score_diff < 2 and speed_ratio > 2:
            rec = f"For latency-critical production environments, {faster_model} may be preferable given its similar accuracy but significantly lower training time."
        elif score_diff > 10:
            rec = f"The {score_diff:.0f}% accuracy gap is substantial — {winner['name']} is the clear choice for production unless inference speed is the primary constraint."
        else:
            rec = f"The trade-off between {winner['name']} and {r['name']} depends on whether accuracy or training speed is prioritised for your use case."

        tradeoffs.append({
            "model": r["name"],
            "scoreDiff": round(score_diff, 2),
            "speedRatio": round(speed_ratio, 2),
            "fasterModel": faster_model,
            "summary": summary,
            "recommendation": rec,
        })
    return tradeoffs


# ─────────────────────────────────────────────────────────────────────────────
# ███  AI PRODUCTION RECOMMENDATION  ███
# ─────────────────────────────────────────────────────────────────────────────
def generate_ai_recommendation(results: list, task_type: str, row_count: int,
                                 health_score: int, imbalance_strategy: str) -> dict:
    """Generate an opinionated, data-driven recommendation for production use."""
    winner = results[0]
    w_score = winner["score"]
    w_time  = winner["executionTime"]

    # Find fastest model within 3% of winner
    prod_candidate = winner
    for r in results:
        gap = abs(w_score - r["score"]) * 100
        if gap <= 3 and r["executionTime"] < prod_candidate["executionTime"]:
            prod_candidate = r

    # Core recommendation text
    metric_name = "Accuracy" if task_type == "Classification" else "R²"
    score_pct = f"{w_score*100:.1f}%" if task_type == "Classification" else f"{w_score:.4f}"

    if prod_candidate["name"] == winner["name"]:
        headline = f"Deploy {winner['name']} — it achieves the highest {metric_name} ({score_pct}) on this dataset with no alternative offering comparable accuracy at lower cost."
    else:
        headline = f"Consider {prod_candidate['name']} for production — it matches {winner['name']}'s {metric_name} within 3% while training {prod_candidate['executionTime']/max(winner['executionTime'],1):.1f}× faster."

    # Context notes
    notes = []
    if health_score < 60:
        notes.append("⚠️ Data quality is below 60/100. Improve dataset quality before deploying any model to production.")
    if "SMOTE" in imbalance_strategy:
        notes.append("ℹ️ SMOTE was used to correct class imbalance. Evaluate on a hold-out set collected before SMOTE to get true production metrics.")
    if row_count < 500:
        notes.append("⚠️ Small dataset (<500 rows) — production confidence is limited. Collect more data or apply cross-validation.")
    if w_score < (0.70 if task_type == "Classification" else 0.50):
        notes.append("⚠️ Model performance is below typical production thresholds. Consider feature engineering or a larger dataset before shipping.")

    # Monitoring advice
    monitoring = f"Monitor {metric_name} drift in production using a rolling evaluation window. Retrain when {metric_name} drops by more than 5% from the baseline of {score_pct}."

    return {
        "productionModel": prod_candidate["name"],
        "headline": headline,
        "rationale": get_justification(prod_candidate["name"])["why"],
        "notes": notes,
        "monitoringAdvice": monitoring,
        "confidenceLevel": "High" if health_score >= 80 and row_count >= 500 else
                           "Medium" if health_score >= 60 and row_count >= 200 else "Low",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Column-type detection
# ─────────────────────────────────────────────────────────────────────────────
def detect_column_types(df: pd.DataFrame, target_col: str):
    num_cols, low_cat_cols, high_cat_cols, text_cols, date_cols = [], [], [], [], []
    for col in df.columns:
        if col == target_col:
            continue
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            date_cols.append(col)
            continue
        if pd.api.types.is_string_dtype(s) or s.dtype == object:
            try:
                full_parsed = pd.to_datetime(s, errors="coerce")
                if full_parsed.notna().mean() > 0.8:
                    df[col] = full_parsed
                    date_cols.append(col)
                    continue
            except Exception:
                pass
            avg_len = s.dropna().astype(str).str.len().mean() if s.notna().any() else 0
            n_unique = s.nunique()
            n_valid  = s.notna().sum()
            if avg_len > 50:
                text_cols.append(col)
            elif n_unique / max(n_valid, 1) > 0.5 or n_unique > 50:
                high_cat_cols.append(col)
            else:
                low_cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            num_cols.append(col)
        else:
            low_cat_cols.append(col)
    return num_cols, low_cat_cols, high_cat_cols, text_cols, date_cols


# ─────────────────────────────────────────────────────────────────────────────
# Datetime expansion
# ─────────────────────────────────────────────────────────────────────────────
def expand_datetime_features(df: pd.DataFrame, date_cols: list):
    df = df.copy()
    new_num = []
    for col in date_cols:
        try:
            s = pd.to_datetime(df[col], errors="coerce")
            for suffix, accessor in [("__year", s.dt.year), ("__month", s.dt.month),
                                       ("__day", s.dt.day), ("__dow", s.dt.dayofweek)]:
                nc = f"{col}{suffix}"
                df[nc] = accessor.astype("float32")
                new_num.append(nc)
            df.drop(columns=[col], inplace=True)
        except Exception as exc:
            log(f"  Datetime expand failed for '{col}': {exc}")
    return df, new_num


# ─────────────────────────────────────────────────────────────────────────────
# Winsorization
# ─────────────────────────────────────────────────────────────────────────────
def winsorize(df: pd.DataFrame, num_cols: list) -> pd.DataFrame:
    df = df.copy()
    for col in num_cols:
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lower=lo, upper=hi)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Imbalance handling
# ─────────────────────────────────────────────────────────────────────────────
def handle_imbalance(X_train, y_train, task_type: str):
    if task_type != "Classification":
        return X_train, y_train, "none"
    y_arr = y_train if isinstance(y_train, np.ndarray) else np.array(y_train)
    classes, counts = np.unique(y_arr, return_counts=True)
    if len(counts) < 2:
        return X_train, y_train, "single class"
    ratio = counts.max() / (counts.min() + 1e-9)
    if ratio < 3.0:
        return X_train, y_train, "balanced — no action needed"
    log(f"  Imbalance ratio {ratio:.1f}× — applying SMOTE")
    try:
        from imblearn.over_sampling import SMOTE
        k = int(min(5, counts.min() - 1))
        if k < 1:
            return X_train, y_train, "class_weight=balanced"
        sm = SMOTE(k_neighbors=k, random_state=42)
        X_res, y_res = sm.fit_resample(X_train, y_arr)
        log(f"  SMOTE: {len(y_arr)} → {len(y_res)} samples")
        return X_res, y_res, f"SMOTE (k={k})"
    except Exception as exc:
        log(f"  SMOTE failed ({exc}) → class_weight='balanced'")
        return X_train, y_train, "class_weight=balanced"


# ─────────────────────────────────────────────────────────────────────────────
# Feature importances
# ─────────────────────────────────────────────────────────────────────────────
def get_feature_importances(model, preprocessor, top_n: int = 5) -> list:
    try:
        out_names = []
        for tf_name, tf_obj, tf_cols in preprocessor.transformers_:
            if tf_name == "num":
                out_names += list(tf_cols)
            elif tf_name == "low_cat":
                enc = tf_obj.named_steps.get("enc") or tf_obj[-1]
                if hasattr(enc, "get_feature_names_out"):
                    out_names += list(enc.get_feature_names_out(tf_cols))
                else:
                    out_names += [f"{c}_enc" for c in tf_cols]
            elif tf_name.startswith("text_"):
                col_name = tf_name[5:]
                inner = tf_obj
                if hasattr(inner, "tfidf_") and inner.tfidf_:
                    vocab = inner.tfidf_.get_feature_names_out()
                    out_names += [f"tfidf({col_name}):{w}" for w in vocab]
                else:
                    out_names += [f"tfidf_{i}" for i in range(100)]
            else:
                out_names += tf_cols if isinstance(tf_cols, list) else [str(tf_cols)]
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        elif hasattr(model, "coef_"):
            c = model.coef_
            imp = np.abs(c).mean(axis=0) if c.ndim > 1 else np.abs(c[0])
        else:
            return []
        n = min(len(imp), len(out_names))
        pairs = sorted(zip(out_names[:n], imp[:n].tolist()), key=lambda x: -x[1])
        return [{"feature": f, "importance": round(float(v), 6)} for f, v in pairs[:top_n]]
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Code blueprint generator
# ─────────────────────────────────────────────────────────────────────────────
def generate_blueprint(winner_name, task_type, num_cols, low_cat_cols,
                        text_cols, imbalance_strategy, hyperparams):
    is_cls = task_type == "Classification"
    cw_arg = ", class_weight='balanced'" if "balanced" in imbalance_strategy or "SMOTE" in imbalance_strategy else ""
    model_init_map = {
        "Logistic Regression": f"LogisticRegression(max_iter=1000{cw_arg}, random_state=42)",
        "Random Forest": f"RandomForestClassifier(n_estimators=150{cw_arg}, random_state=42)" if is_cls else "RandomForestRegressor(n_estimators=150, random_state=42)",
        "SVC": f"SVC(kernel='rbf', probability=True{cw_arg}, random_state=42)",
        "SVR": "SVR(kernel='rbf')",
        "Linear Regression": "LinearRegression()",
        "MLP": f"MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)" if is_cls else "MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)",
    }
    model_init = model_init_map.get(winner_name, "# Model not recognized")
    hp_comment = "\n".join(f"    #   {k}: {v}" for k, v in hyperparams.items()) or "    #   (no params)"
    smote_block = ""
    if "SMOTE" in imbalance_strategy:
        smote_block = textwrap.dedent("""
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(k_neighbors=5, random_state=42)
        X_train_arr, y_train = sm.fit_resample(X_train_arr, y_train)
        """).rstrip()

    code = textwrap.dedent(f"""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  Model-Race v4 — Auto-Generated Winning Pipeline                ║
    # ║  Winner  : {winner_name:<52} ║
    # ║  Task    : {task_type:<52} ║
    # ║  Strategy: {imbalance_strategy:<52} ║
    # ╚══════════════════════════════════════════════════════════════════╝

    # ── Hyperparameters ───────────────────────────────────────────────
{hp_comment}

    import pandas as pd, numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.svm import SVC, SVR

    class TextColumnTransformer(BaseEstimator, TransformerMixin):
        def __init__(self, max_features=100):
            self.max_features = max_features; self.tfidf_ = None
        def _flatten(self, X):
            return X.iloc[:, 0].fillna("").astype(str) if hasattr(X, "iloc") else pd.Series(X).fillna("").astype(str)
        def fit(self, X, y=None):
            self.tfidf_ = TfidfVectorizer(max_features=self.max_features); self.tfidf_.fit(self._flatten(X)); return self
        def transform(self, X):
            return self.tfidf_.transform(self._flatten(X)).toarray()

    df = pd.read_csv("your_dataset.csv")
    TARGET = "your_target_column"
    X = df.drop(columns=[TARGET]); y = df[TARGET]

    num_cols     = {num_cols!r}
    low_cat_cols = {low_cat_cols!r}
    text_cols    = {text_cols!r}

    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
    if low_cat_cols:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=20))]), low_cat_cols))
    for col in text_cols:
        transformers.append((f"text_{{col}}", TextColumnTransformer(max_features=100), [col]))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,
        stratify=(y if "{task_type}" == "Classification" else None))
    X_train_arr = preprocessor.fit_transform(X_train)
    X_test_arr  = preprocessor.transform(X_test)
    {smote_block}
    model = {model_init}
    model.fit(X_train_arr, y_train)
    preds = model.predict(X_test_arr)
    """).strip()
    return code


# ─────────────────────────────────────────────────────────────────────────────
# EDA summary
# ─────────────────────────────────────────────────────────────────────────────
def compute_eda(df: pd.DataFrame, target_col: str) -> dict:
    num_df = df.select_dtypes(include="number")
    missing = df.isnull().sum()
    missing_info = [{"column": c, "missing": int(missing[c]), "pct": round(float(missing[c]/len(df)*100), 1)}
                    for c in df.columns if missing[c] > 0]
    numeric_stats = []
    for col in num_df.columns[:10]:
        s = df[col].dropna()
        if len(s) == 0: continue
        numeric_stats.append({"column": col, "mean": round(float(s.mean()), 4), "median": round(float(s.median()), 4),
                               "std": round(float(s.std()), 4), "min": round(float(s.min()), 4), "max": round(float(s.max()), 4)})
    top_correlations = []
    if target_col in num_df.columns and len(num_df.columns) > 1:
        corr = num_df.corr()[target_col].drop(target_col, errors="ignore")
        for feat in corr.abs().sort_values(ascending=False).head(8).index:
            top_correlations.append({"feature": feat, "correlation": round(float(corr[feat]), 4)})
    return {
        "missingValues": missing_info, "numericStats": numeric_stats, "topCorrelations": top_correlations,
        "dtypeSummary": {"numeric": int(len(num_df.columns)), "categorical": int(len(df.select_dtypes(include=["object","category"]).columns)), "total": int(len(df.columns))},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Train single model
# ─────────────────────────────────────────────────────────────────────────────
def train_one(name, model, X_train, X_test, y_train, y_test, task_type, label_classes=None):
    t0 = time.time()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    elapsed = round((time.time() - t0) * 1000, 1)
    result = {"name": name, "executionTime": elapsed, "confusionMatrix": None, "rocCurve": None, "hyperparams": {}, "metrics": {}}

    if task_type == "Classification":
        acc  = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec  = float(recall_score(y_test, preds,    average="weighted", zero_division=0))
        f1   = float(f1_score(y_test, preds,        average="weighted", zero_division=0))
        result.update({"score": round(acc, 4), "metric": "Accuracy",
                        "metrics": {"accuracy": round(acc, 4), "precision": round(prec, 4),
                                    "recall": round(rec, 4), "f1": round(f1, 4)}})
        try:
            n_cls = len(np.unique(y_test))
            if n_cls == 2:
                proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else \
                        (model.decision_function(X_test) if hasattr(model, "decision_function") else None)
                if proba is not None:
                    auc = float(roc_auc_score(y_test, proba))
                    result["metrics"]["roc_auc"] = round(auc, 4)
                    fpr, tpr, _ = roc_curve(y_test, proba)
                    step = max(1, len(fpr) // 60)
                    result["rocCurve"] = {"fpr": [round(float(x), 4) for x in fpr[::step]], "tpr": [round(float(x), 4) for x in tpr[::step]]}
            elif hasattr(model, "predict_proba"):
                auc = float(roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr", average="weighted"))
                result["metrics"]["roc_auc"] = round(auc, 4)
        except Exception:
            pass
        cm = confusion_matrix(y_test, preds)
        result["confusionMatrix"] = {"matrix": cm.tolist(), "labels": [str(c) for c in (label_classes or sorted(set(y_test)))]}
    else:
        r2   = float(r2_score(y_test, preds))
        mae  = float(mean_absolute_error(y_test, preds))
        mse  = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        result.update({"score": round(r2, 4), "metric": "R²",
                        "metrics": {"r2": round(r2, 4), "mae": round(mae, 4), "mse": round(mse, 4), "rmse": round(rmse, 4)}})

    try:
        p = model.get_params()
        if "Logistic" in name:      result["hyperparams"] = {"C": p.get("C"), "solver": p.get("solver"), "max_iter": p.get("max_iter")}
        elif "Random Forest" in name: result["hyperparams"] = {"n_estimators": p.get("n_estimators"), "max_depth": str(p.get("max_depth")), "min_samples_split": p.get("min_samples_split")}
        elif name in ("SVC","SVR"):  result["hyperparams"] = {"kernel": p.get("kernel"), "C": p.get("C"), "gamma": str(p.get("gamma"))}
        elif name == "MLP":          result["hyperparams"] = {"hidden_layer_sizes": str(p.get("hidden_layer_sizes")), "activation": p.get("activation"), "max_iter": p.get("max_iter")}
        elif "Linear" in name:       result["hyperparams"] = {"fit_intercept": p.get("fit_intercept")}
    except Exception:
        pass
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Model catalogue
# ─────────────────────────────────────────────────────────────────────────────
def build_model_catalogue(task_type, row_count, imbalance_strategy):
    use_cw = "balanced" in imbalance_strategy or "SMOTE" in imbalance_strategy
    cw = "balanced" if use_cw else None
    if task_type == "Classification":
        catalogue = {
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight=cw, random_state=42),
            "Random Forest":       RandomForestClassifier(n_estimators=150, class_weight=cw, random_state=42),
            "SVC":                 SVC(kernel="rbf", probability=True, class_weight=cw, random_state=42),
        }
    else:
        catalogue = {
            "Linear Regression": LinearRegression(),
            "Random Forest":     RandomForestRegressor(n_estimators=150, random_state=42),
            "SVR":               SVR(kernel="rbf"),
        }
    if row_count >= 1000:
        log("  Dataset ≥ 1000 rows — unlocking MLP Boss Level 👾")
        if task_type == "Classification":
            catalogue["MLP"] = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
        else:
            catalogue["MLP"] = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
    return catalogue


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 3:
        print(json.dumps({"error": "Usage: engine.py <csv_path> <target_column>"}))
        sys.exit(1)

    csv_path, target_col = sys.argv[1], sys.argv[2]

    try:
        log("Loading dataset…")
        df = pd.read_csv(csv_path, low_memory=False)
        if df.empty:
            raise ValueError("Uploaded file is empty.")
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found. Available: {list(df.columns)[:10]}")
        row_count, col_count = len(df), len(df.columns)
        log(f"  {row_count:,} rows × {col_count} columns loaded")

        # ── Task inference (needed for health audit) ──────────────────────
        task_type_early = infer_task(df[target_col].dropna())

        # ── Data Health Audit ─────────────────────────────────────────────
        log("Running Data Health Audit…")
        health_audit = compute_data_health(df, target_col, task_type_early)
        log(f"  Health Score: {health_audit['healthScore']}/100  Grade: {health_audit['grade']}")
        for issue in health_audit["issues"]:
            log(f"  [{issue['severity'].upper()}] {issue['message']}")

        # ── EDA ───────────────────────────────────────────────────────────
        log("Running exploratory data analysis…")
        eda = compute_eda(df, target_col)
        missing_before = int(df.isnull().sum().sum())
        log(f"  {missing_before:,} total missing values detected")

        # ── Separate target ───────────────────────────────────────────────
        X = df.drop(columns=[target_col])
        y = df[target_col].copy()
        valid = y.notna()
        X, y = X[valid], y[valid]
        if len(y) < 20:
            raise ValueError("Need at least 20 rows with non-null target.")

        task_type = infer_task(y)
        log(f"Task inferred: {task_type}")

        label_classes = None
        if task_type == "Classification":
            le_target = LabelEncoder()
            le_target.fit(y.astype(str))
            label_classes = list(le_target.classes_)
            y = le_target.transform(y.astype(str))
            log(f"  {len(label_classes)} classes → {label_classes[:8]}" + ("…" if len(label_classes) > 8 else ""))

        log("Detecting column types…")
        num_cols, low_cat_cols, high_cat_cols, text_cols, date_cols = detect_column_types(X, target_col)
        log(f"  numeric={len(num_cols)}  low-cat={len(low_cat_cols)}  high-cat={len(high_cat_cols)}  text={len(text_cols)}  datetime={len(date_cols)}")

        if date_cols:
            log("Expanding datetime features…")
            X, new_num = expand_datetime_features(X, date_cols)
            num_cols = num_cols + new_num

        if high_cat_cols:
            log(f"  Dropping {len(high_cat_cols)} high-cardinality column(s)")
            X = X.drop(columns=high_cat_cols, errors="ignore")

        X = X.loc[:, X.isnull().mean() < 0.80]

        log("Winsorizing numeric outliers…")
        num_cols     = [c for c in num_cols     if c in X.columns]
        low_cat_cols = [c for c in low_cat_cols if c in X.columns]
        text_cols    = [c for c in text_cols    if c in X.columns]
        X = winsorize(X, num_cols)

        if X.empty:
            raise ValueError("No usable feature columns remain.")
        feature_count = len(X.columns)
        log(f"  Final feature count: {feature_count}")

        log("Building ColumnTransformer…")
        transformers = []
        if num_cols:
            transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols))
        if low_cat_cols:
            transformers.append(("low_cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=20))]), low_cat_cols))
        for col in text_cols:
            transformers.append((f"text_{col}", TextColumnTransformer(max_features=100), [col]))
        if not transformers:
            raise ValueError("Could not build any preprocessing transformers.")
        preprocessor = ColumnTransformer(transformers, remainder="drop")

        log("Splitting 80/20…")
        try:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=(y if task_type == "Classification" else None))
        except Exception:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

        log("Fitting preprocessor…")
        Xtr_arr = preprocessor.fit_transform(Xtr)
        Xte_arr = preprocessor.transform(Xte)
        log(f"  Transformed shape: {Xtr_arr.shape}")

        Xtr_arr, ytr, imbalance_strategy = handle_imbalance(Xtr_arr, ytr, task_type)

        catalogue = build_model_catalogue(task_type, row_count, imbalance_strategy)
        log(f"Racing {len(catalogue)} models: {list(catalogue.keys())}")

        results = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            future_map = {pool.submit(train_one, name, mdl, Xtr_arr, Xte_arr, ytr, yte, task_type, label_classes): name
                          for name, mdl in catalogue.items()}
            for fut in as_completed(future_map):
                mname = future_map[fut]
                try:
                    r = fut.result()
                    results.append(r)
                    log(f"  ✓ {mname}: score={r['score']:.4f}  ({r['executionTime']}ms)")
                except Exception as exc:
                    log(f"  ✗ {mname} failed: {exc}")
                    results.append({"name": mname, "score": 0.0, "executionTime": 0,
                                    "metric": "Accuracy" if task_type == "Classification" else "R²",
                                    "metrics": {}, "hyperparams": {}, "confusionMatrix": None, "rocCurve": None})

        results.sort(key=lambda x: x["score"], reverse=True)
        for i, r in enumerate(results):
            r["rank"] = i + 1
            # Attach justification to each model result
            r["justification"] = get_justification(r["name"])
            # Attach plain-English interpretations
            r["interpretation"] = interpret_metrics(r["metrics"], task_type, r["name"], row_count)

        winner = results[0]
        log(f"🏆 Winner: {winner['name']}  score={winner['score']:.4f}")

        log("Computing feature importances…")
        winning_model = catalogue.get(winner["name"])
        feat_importances = []
        if winning_model:
            feat_importances = get_feature_importances(winning_model, preprocessor)
            if feat_importances:
                log(f"  Top-3: {[f['feature'] for f in feat_importances[:3]]}")

        log("Computing trade-off analysis…")
        tradeoffs = compute_tradeoffs(results, task_type)

        log("Generating AI recommendation…")
        ai_recommendation = generate_ai_recommendation(results, task_type, row_count, health_audit["healthScore"], imbalance_strategy)
        log(f"  Recommendation: {ai_recommendation['productionModel']}")

        log("Generating code blueprint…")
        blueprint = generate_blueprint(winner["name"], task_type, num_cols, low_cat_cols, text_cols, imbalance_strategy, winner["hyperparams"])

        preprocessed_b64 = None
        try:
            Xclean = X.copy()
            for c in num_cols:
                if c in Xclean.columns: Xclean[c] = Xclean[c].fillna(Xclean[c].median())
            for c in low_cat_cols:
                if c in Xclean.columns:
                    mode_ = Xclean[c].mode()
                    Xclean[c] = Xclean[c].fillna(mode_.iloc[0] if len(mode_) else "unknown")
            for c in text_cols:
                if c in Xclean.columns: Xclean[c] = Xclean[c].fillna("")
            Xclean[target_col] = df[target_col][valid].values
            preprocessed_b64 = base64.b64encode(Xclean.to_csv(index=False).encode()).decode()
        except Exception as exc:
            log(f"  CSV export failed: {exc}")

        log("Done — emitting JSON.")

        output = {
            "success": True,
            "taskType": task_type,
            "metric": "Accuracy" if task_type == "Classification" else "R²",
            "winner": winner["name"],
            "rowCount": row_count,
            "columnCount": col_count,
            "featureCount": feature_count,
            "missingValuesFilled": missing_before,
            "imbalanceStrategy": imbalance_strategy,
            "columnTypes": {"numeric": num_cols, "lowCardinality": low_cat_cols,
                            "text": text_cols, "datetime": date_cols, "highCardinality": high_cat_cols},
            "models": results,
            "eda": eda,
            "healthAudit": health_audit,
            "featureImportances": feat_importances,
            "tradeoffs": tradeoffs,
            "aiRecommendation": ai_recommendation,
            "codeBlueprint": blueprint,
            "preprocessedCsvB64": preprocessed_b64,
        }
        print(json.dumps(output))

    except Exception as exc:
        log(f"FATAL: {exc}")
        print(json.dumps({"success": False, "error": str(exc), "trace": traceback.format_exc()}))
        sys.exit(1)


if __name__ == "__main__":
    main()
