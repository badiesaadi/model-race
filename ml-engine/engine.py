#!/usr/bin/env python3
"""
engine.py  ─  Model-Race v3 | Universal Auto-ML Engine
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Handles : numerics (scaling + outlier winsorization)
          categoricals (OneHot for low-card, drop for high-card)
          text columns (TF-IDF via custom wrapper)
          datetime columns (year / month / day / dayofweek)
          imbalanced targets (SMOTE or class_weight fallback)
          MLP "Boss Level" when dataset >= 1000 rows
Streams : [LOG] lines → stderr  (Node reads as real-time UI logs)
Emits   : single JSON blob → stdout  (final result)
"""

import sys, json, time, warnings, traceback, base64, textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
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
    """Write a [LOG] line to stderr — Node.js streams this to the UI in real-time."""
    print(f"[LOG] {msg}", file=sys.stderr, flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Custom transformer: wraps TfidfVectorizer for use inside ColumnTransformer
# (ColumnTransformer passes a 2-D DataFrame slice; TF-IDF needs a 1-D iterable)
# ─────────────────────────────────────────────────────────────────────────────
class TextColumnTransformer(BaseEstimator, TransformerMixin):
    """Flatten a single-column DataFrame slice → TF-IDF dense matrix."""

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
# Column-type detection
# ─────────────────────────────────────────────────────────────────────────────
def detect_column_types(df: pd.DataFrame, target_col: str):
    """
    Returns (num_cols, low_cat_cols, high_cat_cols, text_cols, date_cols).
    Modifies df in-place for detected datetime columns.
    """
    num_cols, low_cat_cols, high_cat_cols, text_cols, date_cols = [], [], [], [], []

    for col in df.columns:
        if col == target_col:
            continue
        s = df[col]

        # Already datetime dtype
        if pd.api.types.is_datetime64_any_dtype(s):
            date_cols.append(col)
            continue

        # ── String / object columns ───────────────────────────────────────
        if pd.api.types.is_string_dtype(s) or s.dtype == object:
            # Attempt datetime parse
            try:
                full_parsed = pd.to_datetime(s, errors="coerce")
                if full_parsed.notna().mean() > 0.8:
                    df[col] = full_parsed
                    date_cols.append(col)
                    continue
            except Exception:
                pass

            # Text vs. categorical
            avg_len = s.dropna().astype(str).str.len().mean() if s.notna().any() else 0
            n_unique = s.nunique()
            n_valid  = s.notna().sum()

            if avg_len > 50:
                text_cols.append(col)
            elif n_unique / max(n_valid, 1) > 0.5 or n_unique > 50:
                high_cat_cols.append(col)  # ID-like → will be dropped
            else:
                low_cat_cols.append(col)

        # ── Numeric columns ───────────────────────────────────────────────
        elif pd.api.types.is_numeric_dtype(s):
            num_cols.append(col)
        # ── Anything else (bool, category, etc.) → treat as low-cardinality cat
        else:
            low_cat_cols.append(col)

    return num_cols, low_cat_cols, high_cat_cols, text_cols, date_cols


# ─────────────────────────────────────────────────────────────────────────────
# Datetime feature engineering
# ─────────────────────────────────────────────────────────────────────────────
def expand_datetime_features(df: pd.DataFrame, date_cols: list):
    """Add __year/__month/__day/__dow columns; drop originals. Returns (df, new_num_cols)."""
    df = df.copy()
    new_num = []
    for col in date_cols:
        try:
            s = pd.to_datetime(df[col], errors="coerce")
            for suffix, accessor in [
                ("__year",  s.dt.year),
                ("__month", s.dt.month),
                ("__day",   s.dt.day),
                ("__dow",   s.dt.dayofweek),
            ]:
                new_col = f"{col}{suffix}"
                df[new_col] = accessor.astype("float32")
                new_num.append(new_col)
            df.drop(columns=[col], inplace=True)
            log(f"  Datetime '{col}' → extracted year / month / day / dayofweek")
        except Exception as exc:
            log(f"  Datetime expand failed for '{col}': {exc}")
    return df, new_num


# ─────────────────────────────────────────────────────────────────────────────
# Outlier winsorization
# ─────────────────────────────────────────────────────────────────────────────
def winsorize(df: pd.DataFrame, num_cols: list) -> pd.DataFrame:
    df = df.copy()
    for col in num_cols:
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue  # guard: skip str/object cols that snuck into num_cols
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

    log(f"  Imbalance ratio {ratio:.1f}× detected — attempting SMOTE")
    try:
        from imblearn.over_sampling import SMOTE
        k = int(min(5, counts.min() - 1))
        if k < 1:
            log("  Minority class too small for SMOTE → using class_weight='balanced'")
            return X_train, y_train, "class_weight=balanced"
        sm = SMOTE(k_neighbors=k, random_state=42)
        X_res, y_res = sm.fit_resample(X_train, y_arr)
        log(f"  SMOTE complete: {len(y_arr)} → {len(y_res)} samples (k={k})")
        return X_res, y_res, f"SMOTE (k={k})"
    except Exception as exc:
        log(f"  SMOTE failed ({exc}) → class_weight='balanced'")
        return X_train, y_train, "class_weight=balanced"


# ─────────────────────────────────────────────────────────────────────────────
# Feature importance
# ─────────────────────────────────────────────────────────────────────────────
def get_feature_importances(model, preprocessor, top_n: int = 5) -> list:
    try:
        out_names = []
        for tf_name, tf_obj, tf_cols in preprocessor.transformers_:
            if tf_name == "num":
                out_names += list(tf_cols)
            elif tf_name == "low_cat":
                enc = tf_obj.named_steps.get("enc") or tf_obj.named_steps.get("encoder") or tf_obj[-1]
                if hasattr(enc, "get_feature_names_out"):
                    out_names += list(enc.get_feature_names_out(tf_cols))
                else:
                    out_names += [f"{c}_enc" for c in tf_cols]
            elif tf_name.startswith("text_"):
                col_name = tf_name[5:]
                inner = tf_obj  # TextColumnTransformer
                if hasattr(inner, "tfidf_") and inner.tfidf_ is not None:
                    vocab = inner.tfidf_.get_feature_names_out()
                    out_names += [f"tfidf({col_name}):{w}" for w in vocab]
                else:
                    out_names += [f"tfidf({col_name}):{i}" for i in range(100)]
            else:
                if isinstance(tf_cols, list):
                    out_names += tf_cols
                else:
                    out_names += [str(tf_cols)]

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
def generate_blueprint(winner_name: str, task_type: str,
                       num_cols: list, low_cat_cols: list, text_cols: list,
                       imbalance_strategy: str, hyperparams: dict) -> str:
    is_cls = task_type == "Classification"
    cw_arg = ", class_weight='balanced'" if "balanced" in imbalance_strategy or "SMOTE" in imbalance_strategy else ""

    model_init_map = {
        "Logistic Regression": f"LogisticRegression(max_iter=1000{cw_arg}, random_state=42)",
        "Random Forest": (
            f"RandomForestClassifier(n_estimators=150{cw_arg}, random_state=42)"
            if is_cls else
            "RandomForestRegressor(n_estimators=150, random_state=42)"
        ),
        "SVC": f"SVC(kernel='rbf', probability=True{cw_arg}, random_state=42)",
        "SVR": "SVR(kernel='rbf')",
        "Linear Regression": "LinearRegression()",
        "MLP": (
            "MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)"
            if is_cls else
            "MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)"
        ),
    }
    model_init = model_init_map.get(winner_name, "# Model not recognized")
    hp_comment = "\n".join(f"    #   {k}: {v}" for k, v in hyperparams.items()) or "    #   (no params)"
    smote_block = ""
    if "SMOTE" in imbalance_strategy:
        smote_block = textwrap.dedent("""
        # ── Imbalance correction (SMOTE) ─────────────────────────
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(k_neighbors=5, random_state=42)
        X_train_arr, y_train = sm.fit_resample(X_train_arr, y_train)
        """).rstrip()

    code = textwrap.dedent(f"""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  Model-Race v3 — Auto-Generated Winning Pipeline                ║
    # ║  Winner  : {winner_name:<52} ║
    # ║  Task    : {task_type:<52} ║
    # ║  Strategy: {imbalance_strategy:<52} ║
    # ╚══════════════════════════════════════════════════════════════════╝

    # ── Hyperparameters used ──────────────────────────────────────────
{hp_comment}

    import pandas as pd
    import numpy as np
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

    # ── Custom text transformer ───────────────────────────────────────
    class TextColumnTransformer(BaseEstimator, TransformerMixin):
        def __init__(self, max_features=100):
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

    # ── Load data ─────────────────────────────────────────────────────
    df = pd.read_csv("your_dataset.csv")
    TARGET = "your_target_column"

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # ── Column groups (auto-detected) ─────────────────────────────────
    num_cols     = {num_cols!r}
    low_cat_cols = {low_cat_cols!r}
    text_cols    = {text_cols!r}

    # ── Build ColumnTransformer ───────────────────────────────────────
    transformers = []

    if num_cols:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ]), num_cols))

    if low_cat_cols:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore",
                                      sparse_output=False,
                                      max_categories=20)),
        ]), low_cat_cols))

    for col in text_cols:
        transformers.append((f"text_{{col}}", TextColumnTransformer(max_features=100), [col]))

    preprocessor = ColumnTransformer(transformers, remainder="drop")

    # ── Train / test split ────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=(y if "{task_type}" == "Classification" else None)
    )
    X_train_arr = preprocessor.fit_transform(X_train)
    X_test_arr  = preprocessor.transform(X_test)
    {smote_block}
    # ── Model ─────────────────────────────────────────────────────────
    model = {model_init}
    model.fit(X_train_arr, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────
    preds = model.predict(X_test_arr)
    """).strip()
    return code


# ─────────────────────────────────────────────────────────────────────────────
# EDA summary
# ─────────────────────────────────────────────────────────────────────────────
def compute_eda(df: pd.DataFrame, target_col: str) -> dict:
    num_df = df.select_dtypes(include="number")
    missing = df.isnull().sum()

    missing_info = [
        {"column": c, "missing": int(missing[c]),
         "pct": round(float(missing[c] / len(df) * 100), 1)}
        for c in df.columns if missing[c] > 0
    ]

    numeric_stats = []
    for col in num_df.columns[:10]:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        numeric_stats.append({
            "column": col,
            "mean":   round(float(s.mean()),   4),
            "median": round(float(s.median()), 4),
            "std":    round(float(s.std()),    4),
            "min":    round(float(s.min()),    4),
            "max":    round(float(s.max()),    4),
        })

    top_correlations = []
    if target_col in num_df.columns and len(num_df.columns) > 1:
        corr = num_df.corr()[target_col].drop(target_col, errors="ignore")
        for feat in corr.abs().sort_values(ascending=False).head(8).index:
            top_correlations.append({
                "feature":     feat,
                "correlation": round(float(corr[feat]), 4),
            })

    return {
        "missingValues":    missing_info,
        "numericStats":     numeric_stats,
        "topCorrelations":  top_correlations,
        "dtypeSummary": {
            "numeric":     int(len(df.select_dtypes(include="number").columns)),
            "categorical": int(len(df.select_dtypes(include=["object", "category"]).columns)),
            "total":       int(len(df.columns)),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Train single model + compute all metrics
# ─────────────────────────────────────────────────────────────────────────────
def train_one(name: str, model, X_train, X_test, y_train, y_test,
              task_type: str, label_classes=None) -> dict:
    t0 = time.time()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    elapsed = round((time.time() - t0) * 1000, 1)

    result = {
        "name":           name,
        "executionTime":  elapsed,
        "confusionMatrix": None,
        "rocCurve":       None,
        "hyperparams":    {},
        "metrics":        {},
    }

    if task_type == "Classification":
        acc  = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec  = float(recall_score(y_test, preds,    average="weighted", zero_division=0))
        f1   = float(f1_score(y_test, preds,        average="weighted", zero_division=0))

        result["score"]  = round(acc, 4)
        result["metric"] = "Accuracy"
        result["metrics"] = {
            "accuracy":  round(acc,  4),
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1":        round(f1,   4),
        }

        # ROC-AUC (binary only for curve; multiclass for scalar)
        try:
            n_cls = len(np.unique(y_test))
            if n_cls == 2:
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_test)[:, 1]
                elif hasattr(model, "decision_function"):
                    proba = model.decision_function(X_test)
                else:
                    proba = None
                if proba is not None:
                    auc = float(roc_auc_score(y_test, proba))
                    result["metrics"]["roc_auc"] = round(auc, 4)
                    fpr, tpr, _ = roc_curve(y_test, proba)
                    step = max(1, len(fpr) // 60)
                    result["rocCurve"] = {
                        "fpr": [round(float(x), 4) for x in fpr[::step]],
                        "tpr": [round(float(x), 4) for x in tpr[::step]],
                    }
            else:
                if hasattr(model, "predict_proba"):
                    proba_mc = model.predict_proba(X_test)
                    auc = float(roc_auc_score(y_test, proba_mc,
                                              multi_class="ovr", average="weighted"))
                    result["metrics"]["roc_auc"] = round(auc, 4)
        except Exception:
            pass

        # Confusion matrix
        cm = confusion_matrix(y_test, preds)
        result["confusionMatrix"] = {
            "matrix": cm.tolist(),
            "labels": [str(c) for c in (label_classes or sorted(set(y_test)))],
        }

    else:  # Regression
        r2   = float(r2_score(y_test, preds))
        mae  = float(mean_absolute_error(y_test, preds))
        mse  = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))

        result["score"]  = round(r2, 4)
        result["metric"] = "R²"
        result["metrics"] = {
            "r2":   round(r2,   4),
            "mae":  round(mae,  4),
            "mse":  round(mse,  4),
            "rmse": round(rmse, 4),
        }

    # Hyperparams
    try:
        p = model.get_params()
        if "Logistic" in name:
            result["hyperparams"] = {
                "C": p.get("C"), "solver": p.get("solver"), "max_iter": p.get("max_iter"),
            }
        elif "Random Forest" in name:
            result["hyperparams"] = {
                "n_estimators":      p.get("n_estimators"),
                "max_depth":         str(p.get("max_depth")),
                "min_samples_split": p.get("min_samples_split"),
            }
        elif name in ("SVC", "SVR"):
            result["hyperparams"] = {
                "kernel": p.get("kernel"), "C": p.get("C"), "gamma": str(p.get("gamma")),
            }
        elif name == "MLP":
            result["hyperparams"] = {
                "hidden_layer_sizes": str(p.get("hidden_layer_sizes")),
                "activation":         p.get("activation"),
                "max_iter":           p.get("max_iter"),
            }
        elif "Linear" in name:
            result["hyperparams"] = {"fit_intercept": p.get("fit_intercept")}
    except Exception:
        pass

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Model catalogue
# ─────────────────────────────────────────────────────────────────────────────
def build_model_catalogue(task_type: str, row_count: int,
                          imbalance_strategy: str) -> dict:
    use_cw = "balanced" in imbalance_strategy or "SMOTE" in imbalance_strategy
    cw = "balanced" if use_cw else None

    if task_type == "Classification":
        catalogue = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, class_weight=cw, random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=150, class_weight=cw, random_state=42),
            "SVC": SVC(
                kernel="rbf", probability=True, class_weight=cw, random_state=42),
        }
    else:
        catalogue = {
            "Linear Regression": LinearRegression(),
            "Random Forest":     RandomForestRegressor(n_estimators=150, random_state=42),
            "SVR":               SVR(kernel="rbf"),
        }

    if row_count >= 1000:
        log("  Dataset ≥ 1000 rows — adding MLP 👾 Boss Level competitor")
        if task_type == "Classification":
            catalogue["MLP"] = MLPClassifier(
                hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
        else:
            catalogue["MLP"] = MLPRegressor(
                hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)

    return catalogue


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 3:
        print(json.dumps({"error": "Usage: engine.py <csv_path> <target_column>"}))
        sys.exit(1)

    csv_path   = sys.argv[1]
    target_col = sys.argv[2]

    try:
        # ── Load ──────────────────────────────────────────────────────────
        log("Loading dataset…")
        df = pd.read_csv(csv_path, low_memory=False)
        if df.empty:
            raise ValueError("Uploaded file is empty.")
        if target_col not in df.columns:
            raise ValueError(
                f"Target column '{target_col}' not found. "
                f"Available: {list(df.columns)[:10]}"
            )
        row_count, col_count = len(df), len(df.columns)
        log(f"  {row_count:,} rows × {col_count} columns loaded")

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

        # ── Task inference ────────────────────────────────────────────────
        task_type = infer_task(y)
        log(f"Task inferred: {task_type}")

        # ── Encode target ─────────────────────────────────────────────────
        label_classes = None
        le_target     = None
        if task_type == "Classification":
            le_target = LabelEncoder()
            le_target.fit(y.astype(str))
            label_classes = list(le_target.classes_)
            y = le_target.transform(y.astype(str))
            log(f"  {len(label_classes)} classes → {label_classes[:8]}"
                + ("…" if len(label_classes) > 8 else ""))

        # ── Detect column types ───────────────────────────────────────────
        log("Detecting column types…")
        num_cols, low_cat_cols, high_cat_cols, text_cols, date_cols = \
            detect_column_types(X, target_col)
        log(f"  numeric={len(num_cols)}  low-cardinality={len(low_cat_cols)}  "
            f"high-cardinality={len(high_cat_cols)}  text={len(text_cols)}  "
            f"datetime={len(date_cols)}")

        # ── Datetime expansion ────────────────────────────────────────────
        if date_cols:
            log("Expanding datetime features…")
            X, new_num = expand_datetime_features(X, date_cols)
            num_cols = num_cols + new_num

        # ── Drop high-cardinality (ID-like) categoricals ──────────────────
        if high_cat_cols:
            log(f"  Dropping {len(high_cat_cols)} high-cardinality column(s): "
                f"{high_cat_cols[:5]}")
            X = X.drop(columns=high_cat_cols, errors="ignore")

        # ── Drop >80% missing ─────────────────────────────────────────────
        before_drop = len(X.columns)
        X = X.loc[:, X.isnull().mean() < 0.80]
        dropped = before_drop - len(X.columns)
        if dropped:
            log(f"  Dropped {dropped} column(s) with >80% missing data")

        # ── Outlier winsorization (numeric) ───────────────────────────────
        log("Winsorizing numeric outliers (1st – 99th percentile)…")
        num_cols     = [c for c in num_cols     if c in X.columns]
        low_cat_cols = [c for c in low_cat_cols if c in X.columns]
        text_cols    = [c for c in text_cols    if c in X.columns]
        X = winsorize(X, num_cols)

        if X.empty:
            raise ValueError("No usable feature columns remain after preprocessing.")
        feature_count = len(X.columns)
        log(f"  Final feature count: {feature_count}")

        # ── Build ColumnTransformer ───────────────────────────────────────
        log("Building ColumnTransformer pipeline…")
        transformers = []

        if num_cols:
            transformers.append(("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  StandardScaler()),
            ]), num_cols))
            log(f"  Numeric pipeline → {num_cols[:5]}"
                + ("…" if len(num_cols) > 5 else ""))

        if low_cat_cols:
            transformers.append(("low_cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("enc",     OneHotEncoder(handle_unknown="ignore",
                                          sparse_output=False,
                                          max_categories=20)),
            ]), low_cat_cols))
            log(f"  OneHot pipeline → {low_cat_cols[:5]}"
                + ("…" if len(low_cat_cols) > 5 else ""))

        for col in text_cols:
            transformers.append(
                (f"text_{col}", TextColumnTransformer(max_features=100), [col])
            )
            log(f"  TF-IDF pipeline → '{col}' (max_features=100)")

        if not transformers:
            raise ValueError("Could not build any preprocessing transformers.")

        preprocessor = ColumnTransformer(transformers, remainder="drop")

        # ── Train / test split ────────────────────────────────────────────
        log("Splitting data 80/20 (stratified if classification)…")
        try:
            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=0.2, random_state=42,
                stratify=(y if task_type == "Classification" else None),
            )
        except Exception:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

        log("Fitting preprocessor on training split…")
        Xtr_arr = preprocessor.fit_transform(Xtr)
        Xte_arr = preprocessor.transform(Xte)
        log(f"  Transformed training shape: {Xtr_arr.shape}")

        # ── Imbalance handling ────────────────────────────────────────────
        Xtr_arr, ytr, imbalance_strategy = handle_imbalance(Xtr_arr, ytr, task_type)

        # ── Train all models concurrently ─────────────────────────────────
        catalogue = build_model_catalogue(task_type, row_count, imbalance_strategy)
        log(f"Racing {len(catalogue)} model(s): {list(catalogue.keys())}")

        results = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            future_map = {
                pool.submit(train_one, name, mdl,
                            Xtr_arr, Xte_arr, ytr, yte,
                            task_type, label_classes): name
                for name, mdl in catalogue.items()
            }
            for fut in as_completed(future_map):
                mname = future_map[fut]
                try:
                    r = fut.result()
                    results.append(r)
                    log(f"  ✓ {mname}: score={r['score']:.4f}  ({r['executionTime']}ms)")
                except Exception as exc:
                    log(f"  ✗ {mname} failed: {exc}")
                    results.append({
                        "name": mname, "score": 0.0, "executionTime": 0,
                        "metric": "Accuracy" if task_type == "Classification" else "R²",
                        "metrics": {}, "hyperparams": {},
                        "confusionMatrix": None, "rocCurve": None,
                    })

        # ── Rank ──────────────────────────────────────────────────────────
        results.sort(key=lambda x: x["score"], reverse=True)
        for i, r in enumerate(results):
            r["rank"] = i + 1
        winner = results[0]
        log(f"🏆 Winner: {winner['name']}  score={winner['score']:.4f}")

        # ── Feature importances ───────────────────────────────────────────
        log("Computing feature importances for winner…")
        winning_model  = catalogue.get(winner["name"])
        feat_importances = []
        if winning_model is not None:
            feat_importances = get_feature_importances(winning_model, preprocessor)
            if feat_importances:
                log(f"  Top-3: {[f['feature'] for f in feat_importances[:3]]}")

        # ── Code blueprint ────────────────────────────────────────────────
        log("Generating Python code blueprint…")
        blueprint = generate_blueprint(
            winner["name"], task_type,
            num_cols, low_cat_cols, text_cols,
            imbalance_strategy, winner["hyperparams"],
        )

        # ── Preprocessed CSV export ───────────────────────────────────────
        preprocessed_b64 = None
        try:
            Xclean = X.copy()
            for c in num_cols:
                if c in Xclean.columns:
                    Xclean[c] = Xclean[c].fillna(Xclean[c].median())
            for c in low_cat_cols:
                if c in Xclean.columns:
                    mode_ = Xclean[c].mode()
                    Xclean[c] = Xclean[c].fillna(mode_.iloc[0] if len(mode_) else "unknown")
            for c in text_cols:
                if c in Xclean.columns:
                    Xclean[c] = Xclean[c].fillna("")
            Xclean[target_col] = df[target_col][valid].values
            preprocessed_b64 = base64.b64encode(
                Xclean.to_csv(index=False).encode()
            ).decode()
        except Exception as exc:
            log(f"  Preprocessed CSV export failed: {exc}")

        log("Done — emitting final JSON result.")

        output = {
            "success":            True,
            "taskType":           task_type,
            "metric":             "Accuracy" if task_type == "Classification" else "R²",
            "winner":             winner["name"],
            "rowCount":           row_count,
            "columnCount":        col_count,
            "featureCount":       feature_count,
            "missingValuesFilled": missing_before,
            "imbalanceStrategy":  imbalance_strategy,
            "columnTypes": {
                "numeric":        num_cols,
                "lowCardinality": low_cat_cols,
                "text":           text_cols,
                "datetime":       date_cols,
                "highCardinality": high_cat_cols,
            },
            "models":             results,
            "eda":                eda,
            "featureImportances": feat_importances,
            "codeBlueprint":      blueprint,
            "preprocessedCsvB64": preprocessed_b64,
        }
        print(json.dumps(output))

    except Exception as exc:
        log(f"FATAL: {exc}")
        print(json.dumps({
            "success": False,
            "error":   str(exc),
            "trace":   traceback.format_exc(),
        }))
        sys.exit(1)


if __name__ == "__main__":
    main()
