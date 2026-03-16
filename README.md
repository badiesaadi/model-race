# 🏎️ Model Race — Universal Auto-ML Arena

> **Upload any CSV. The arena handles everything — and then teaches you why.**

Model Race is a full-stack **MERN + Python** platform that doesn't just train models — it audits your data, explains every algorithmic choice, interprets every metric in plain English, and tells you exactly which model to deploy in production.

---

## ✨ What's New in v4 (Masterclass Edition)

| Feature | Description |
|---|---|
| 🔬 **Pre-Race Data Audit** | Automatic health scoring (0–100 / A–D) before training begins |
| 🏷️ **Algorithm Justifications** | Hover any model's ℹ icon to see *why* it was selected |
| 📖 **Plain-English Metrics** | Every number explained in context, not just shown |
| ⚡ **Trade-off Analysis** | "Model A is 2× faster with only 1% accuracy loss" |
| 🤖 **AI Production Recommendation** | Opinionated, data-driven deployment advice |
| 🔬 **The Lab Manual** | Dynamic math explainer tab — Confusion Matrix, RMSE, SMOTE, TF-IDF |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      React Frontend (Vite)                       │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐            │
│  │ Race Pane    │ │ Analytics    │ │ Lab Manual   │  ...        │
│  │ RaceTrack    │ │ MetricsPanel │ │ LabManual    │            │
│  │ WinnerCard   │ │ AiRec        │ │ Formulas     │            │
│  │ DataHealth   │ │ TradeOffs    │ │ Callouts     │            │
│  └──────────────┘ └──────────────┘ └──────────────┘            │
└─────────────────────────────┬───────────────────────────────────┘
                              │  HTTP POST /api/race/run (NDJSON stream)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Node.js / Express Backend                      │
│  race.controller.js  ──spawns──▶  Python engine.py             │
│  • Streams [LOG] lines as { type:"log" } NDJSON chunks         │
│  • Emits final { type:"result", data:{...} } on close          │
│  • Saves to MongoDB via Mongoose                                 │
└─────────────────────────────┬───────────────────────────────────┘
                              │  spawn(python engine.py file.csv target)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Python ML Engine (engine.py)                    │
│                                                                   │
│  1. Load CSV / JSON                                               │
│  2. 🔬 Data Health Audit  (score, issues, IQR, skewness)        │
│  3. 🔍 EDA  (missing values, correlations, dtype summary)       │
│  4. Column type detection  (numeric / cat / text / datetime)    │
│  5. Preprocessing pipeline  (winsorize → impute → scale/encode) │
│  6. Handle imbalance  (SMOTE or class_weight='balanced')         │
│  7. Train models concurrently  (ThreadPoolExecutor)             │
│  8. Rank results, attach justifications & interpretations        │
│  9. Compute trade-off analysis between models                    │
│ 10. 🤖 Generate AI production recommendation                    │
│ 11. Generate code blueprint  (copy-paste Python pipeline)       │
│ 12. Emit single JSON blob to stdout                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌───────────────────────────────┐
│     MongoDB (Mongoose)        │
│     RaceHistory collection    │
│     GET /api/race/leaderboard │
└───────────────────────────────┘
```

---

## 🧠 The Smart Logic

### 1. Data Health Audit

Before a single model trains, the engine runs a **quality inspection** and returns a 0–100 Health Score + letter grade (A/B/C/D).

| Penalty Event | Severity | Points Deducted |
|---|---|---|
| > 20% missing values | Critical | −25 |
| > 10% duplicate rows | Critical | −20 |
| Class imbalance > 10:1 | Critical | −20 |
| < 100 rows | Critical | −25 |
| > 5% missing values | Warning | −10 |
| 5–10% duplicate rows | Warning | −5 |
| Class imbalance 3–10:1 | Warning | −8 |
| 500–100 rows | Warning | −10 |
| Avg outlier rate > 10% | Warning | −8 |
| Zero-variance columns | Warning | −5 |

**Statistical analysis** (per numeric column):
- **Skewness**: measures asymmetry of distribution. `|skew| > 1` triggers a warning; `> 2` is critical.
- **Kurtosis**: measures tail heaviness. High kurtosis indicates extreme outlier risk.
- **IQR Outlier Detection**: counts values beyond `[Q1 − 1.5×IQR, Q3 + 1.5×IQR]` (Tukey fence).

### 2. Column-Type Detection

The engine automatically classifies every feature column before building the preprocessing pipeline:

| Type | Detection Logic | Preprocessing |
|---|---|---|
| **Numeric** | `dtype` is float/int | Median imputation → Winsorize → StandardScaler |
| **Low-Cardinality Categorical** | String/object with ≤ 50 unique values | Mode imputation → OneHotEncoder (max 20 categories) |
| **High-Cardinality** | > 50% unique rows or > 50 unique string values | Dropped (likely an ID column) |
| **Text** | String with avg length > 50 chars | TF-IDF vectorisation (top 100 features) |
| **Datetime** | 80%+ rows parseable as date | Expanded to year / month / day / day-of-week numeric columns |

### 3. Imbalance Handling (Classification Only)

When the majority:minority class ratio ≥ 3:1:

1. **SMOTE** (Synthetic Minority Over-sampling Technique) is applied to the training set only. It generates synthetic minority samples by interpolating between real samples and their k-nearest neighbours (`k = min(5, minority_count−1)`).
2. If the minority class is too small for SMOTE (< 6 samples), the engine falls back to `class_weight='balanced'`.
3. The **test set retains the original imbalanced distribution** to accurately reflect production conditions.

### 4. Algorithm Justifications

Every model carries a justification dict explaining:
- **Why** it was selected
- **Strengths** and **Weaknesses**
- **Best for** (domain advice)
- **Complexity** (Big-O notation)

Hover the ℹ icon on any model card in the Analytics pane to see this information.

### 5. Plain-English Metric Interpretation

| Metric | Interpretation Logic |
|---|---|
| Accuracy | Exceptional / Strong / Moderate / Weak + contextual note about imbalance |
| F1-Score | Excellent / Good / Acceptable / Poor + precision-recall balance note |
| Precision vs Recall | Flags imbalance > 0.15 gap, explains which threshold direction to adjust |
| AUC-ROC | Excellent / Good / Marginal / Poor + random-chance warning |
| R² | Excellent / Good / Moderate / Weak / Negative + domain context |
| MAE | Expressed in original target units |
| RMSE | RMSE/MAE ratio diagnostic for outlier error detection |

### 6. Trade-off Analysis

After ranking, the engine compares every non-winner against the winner:
- **Score gap**: `(winner.score − model.score) × 100` in percentage points
- **Speed ratio**: `max(time_A, time_B) / min(time_A, time_B)`
- **Recommendation**: If gap < 2% and speed ratio > 2×, the faster model may be preferable for production.

### 7. AI Production Recommendation

The engine selects the **production candidate** as the fastest model within 3% of the winner's score, then:

1. Generates a one-sentence headline recommendation
2. Adds contextual warnings (low health score, SMOTE usage, small dataset)
3. Provides monitoring advice with a retraining threshold
4. Reports a confidence level (High / Medium / Low) based on health score and row count

---

## 🗂️ Project Structure

```
model-race/
├── package.json                          ← Root: concurrently (starts both servers)
│
├── frontend/                             ← React + Vite + Tailwind
│   └── src/components/
│       ├── AutoRaceDashboard.jsx         ← Main orchestrator (5 panes)
│       ├── DataHealthReport.jsx          ← 🔬 Pre-Race Technical Report card
│       ├── MetricsPanel.jsx              ← 📊 Analytics (AI Rec, justifications, charts)
│       ├── LabManual.jsx                 ← 🔬 Math explainer (dynamic by task type)
│       ├── CodeBlueprint.jsx             ← 🧬 Syntax-highlighted Python pipeline
│       └── SystemLogs.jsx                ← 🖥️ Real-time training terminal
│
├── backend/
│   ├── server.js
│   ├── controllers/race.controller.js    ← NDJSON streaming + MongoDB save
│   ├── models/RaceHistory.js
│   └── routes/race.routes.js
│
└── ml-engine/
    ├── engine.py                         ← v4 Universal Engine (current)
    ├── auto_train.py                     ← v2 legacy
    └── requirements.txt
```

---

## ⚡ Quick Start

### Prerequisites
- Node.js ≥ 18
- Python ≥ 3.10
- MongoDB instance (local or Atlas)

### 1. Clone & install

```bash
git clone https://github.com/badiesaadi/model-race.git
cd model-race
npm install              # root dev dependencies

cd frontend
npm install              # React + Vite + Tailwind + Framer Motion + Recharts

cd ../ml-engine
pip install -r requirements.txt --break-system-packages
```

### 2. Configure environment

Create `backend/.env`:
```env
MONGODB_URI=mongodb://your-connection-string
PORT=5000
```

Create `frontend/.env`:
```env
VITE_API_URL=http://localhost:5000/api
```

### 3. Run

```bash
# From repo root — starts both servers via concurrently:
npm run dev

# Or separately:
cd backend  && npm run dev   # Express on :5000
cd frontend && npm run dev   # Vite on :5173
```

### 4. Use

1. Open `http://localhost:5173`
2. Drag & drop any `.csv` file
3. Select the **target column** from the dropdown
4. Click **🚦 Start the Race**
5. Watch the Data Audit → logs → race animation → results

---

## 📦 Python Dependencies

```
pandas>=2.0
scikit-learn>=1.4
imbalanced-learn>=0.12
numpy>=1.26
scipy>=1.12
```

> **Note for pandas 3.x users:** String columns now have `dtype='str'` instead of `dtype=object`.  
> `engine.py` handles this with `pd.api.types.is_string_dtype(s) or s.dtype == object`.

---

## 🔌 API Reference

### `POST /api/race/run`

**Body (multipart/form-data):**
| Field | Type | Description |
|---|---|---|
| `dataset` | File | `.csv` or `.json` dataset |
| `targetColumn` | string | Name of the column to predict |
| `datasetName` | string | Display name for the leaderboard |

**Response (NDJSON stream):**
```jsonc
{ "type": "log",    "message": "Loading dataset…" }
{ "type": "log",    "message": "Health Score: 85/100  Grade: A" }
{ "type": "result", "data": { /* full result object */ } }
```

**Result object fields:**
```jsonc
{
  "success": true,
  "taskType": "Classification",
  "metric": "Accuracy",
  "winner": "Random Forest",
  "rowCount": 1300,
  "columnCount": 8,
  "featureCount": 9,
  "missingValuesFilled": 12,
  "imbalanceStrategy": "SMOTE (k=5)",
  "columnTypes": { "numeric": [...], "lowCardinality": [...], ... },
  "models": [{
    "name": "Random Forest",
    "score": 0.9231,
    "rank": 1,
    "executionTime": 347,
    "metric": "Accuracy",
    "metrics": { "accuracy": 0.9231, "precision": 0.921, "recall": 0.923, "f1": 0.922 },
    "hyperparams": { "n_estimators": 150, "max_depth": "None" },
    "confusionMatrix": { "matrix": [[...]], "labels": [...] },
    "rocCurve": { "fpr": [...], "tpr": [...] },
    "justification": {
      "why": "Selected for its ability to model complex non-linear...",
      "strengths": [...],
      "weaknesses": [...],
      "bestFor": "Tabular data with mixed feature types...",
      "complexity": "O(n·d·log(n)·trees)"
    },
    "interpretation": {
      "accuracy": "Strong — 92.3% accuracy. The model correctly classifies...",
      "f1": "Excellent F1 of 0.922 — high balance between precision and recall..."
    }
  }],
  "healthAudit": {
    "healthScore": 85,
    "grade": "A",
    "issues": [],
    "featureStats": [{ "column": "age", "skewness": 0.42, "kurtosis": -0.1, "outlierPct": 2.1, ... }],
    "duplicateCount": 0,
    "missingPct": 0.9,
    "imbalanceRatio": 1.2
  },
  "tradeoffs": [{
    "model": "Logistic Regression",
    "scoreDiff": 4.5,
    "speedRatio": 8.2,
    "fasterModel": "Logistic Regression",
    "summary": "Logistic Regression shows 4.5% lower performance...",
    "recommendation": "For latency-critical environments..."
  }],
  "aiRecommendation": {
    "productionModel": "Random Forest",
    "headline": "Deploy Random Forest — it achieves the highest Accuracy (92.3%)...",
    "confidenceLevel": "High",
    "notes": [],
    "monitoringAdvice": "Monitor Accuracy drift in production..."
  },
  "eda": { ... },
  "featureImportances": [{ "feature": "income", "importance": 0.38 }],
  "codeBlueprint": "# Python pipeline string...",
  "preprocessedCsvB64": "base64..."
}
```

### `GET /api/race/leaderboard`

Returns the 20 most recent race results from MongoDB.

---

## 🎓 How to Interpret the Evaluation Reports

### Health Score (Pre-Race Audit)

| Grade | Score | Meaning |
|---|---|---|
| **A** | 85–100 | Clean data, ready to train. Results are highly reliable. |
| **B** | 70–84 | Minor issues detected and handled automatically. |
| **C** | 50–69 | Moderate quality concerns. Results may have some bias. |
| **D** | 0–49 | Significant data quality problems. Improve data before production. |

### Understanding Skewness

- `|skew| < 0.5`: Approximately symmetric → no issue
- `0.5 < |skew| < 1`: Moderately skewed → minor concern
- `|skew| > 1`: Highly skewed → winsorization applied
- `|skew| > 2`: Critical skew → may require log transformation

### The RMSE/MAE Ratio

- `ratio ≈ 1.0`: Errors are uniformly distributed — no outlier predictions
- `ratio > 1.5`: A few predictions are very wrong — investigate those specific rows
- `ratio > 2.0`: Severe outlier predictions — consider removing anomalous training samples

### Precision vs Recall Trade-off

The classification threshold (default 0.5) directly controls this trade-off:

```
Raise threshold → Higher Precision, Lower Recall
  → Fewer false positives, more false negatives
  → Use when: false alarms are expensive (spam filter)

Lower threshold → Higher Recall, Lower Precision
  → Fewer false negatives, more false positives
  → Use when: missing a case is expensive (medical diagnosis)
```

---

## 🛠️ Technology Choices

| Component | Choice | Why |
|---|---|---|
| Frontend | React + Vite | Fast HMR, tree-shaking, JSX |
| Styling | Tailwind CSS | Utility-first, no CSS files |
| Animation | Framer Motion | Declarative spring animations |
| Charts | Recharts | React-native, composable |
| Code display | react-syntax-highlighter | Prism themes, line numbers |
| Backend | Node.js + Express | Non-blocking I/O for NDJSON streaming |
| Database | MongoDB + Mongoose | Schemaless race history storage |
| ML | scikit-learn | Industry-standard, well-documented |
| Imbalance | imbalanced-learn | SMOTE + other resampling strategies |
| Concurrency | ThreadPoolExecutor | Parallel model training without GIL issues for I/O-bound ops |

---

## 📜 License

MIT — use freely, contribute back.

---

*Built with ❤️ as a learning platform to make ML evaluation transparent and educational.*
