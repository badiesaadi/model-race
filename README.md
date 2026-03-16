# 🏎️ Model Race — The Auto-ML Arena

Upload **any** CSV dataset, pick a target column, and watch three ML models race in real-time to claim the best score.

![Model Race Screenshot](./docs/screenshot.png)

---

## ✨ Features

| Feature | Detail |
|---|---|
| **Universal CSV Ingestion** | Drag-and-drop any structured CSV |
| **Smart Task Inference** | Auto-detects Classification vs Regression |
| **Auto-Preprocessing** | StandardScaler + OneHotEncoder + SimpleImputer via ColumnTransformer |
| **Concurrent Training** | 3 models trained in parallel via ThreadPoolExecutor |
| **Visual Race Track** | Framer Motion animated race with live car positions |
| **Historical Leaderboard** | MongoDB-backed race history |

---

## 🏗️ Architecture

```
model-race/
├── frontend/        # React + Vite + Tailwind + Framer Motion
├── backend/         # Node.js + Express + Multer + Mongoose
└── ml-engine/       # Python + pandas + scikit-learn
```

---

## 🚀 Quick Start

### Prerequisites
- Node.js >= 18
- Python 3.9+
- MongoDB (local or Atlas)

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/model-race.git
cd model-race

# Backend
cd backend && npm install

# Frontend
cd ../frontend && npm install

# Python deps
cd ../ml-engine && pip install -r requirements.txt
```

### 2. Environment Variables

```bash
# backend/.env
cp backend/.env.example backend/.env
# Edit MONGO_URI as needed

# frontend/.env
cp frontend/.env.example frontend/.env
```

### 3. Run

```bash
# Terminal 1 — Backend
cd backend && npm run dev

# Terminal 2 — Frontend
cd frontend && npm run dev
```

Open [http://localhost:5173](http://localhost:5173)

---

## 🤖 ML Models

### Classification
- Logistic Regression
- Random Forest Classifier
- Support Vector Classifier (SVC)

**Metric:** Accuracy

### Regression
- Linear Regression
- Random Forest Regressor
- Support Vector Regressor (SVR)

**Metric:** R² Score

---

## 📡 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/race/run` | Upload CSV + run race |
| `GET` | `/api/race/leaderboard` | Fetch last 20 races |
| `GET` | `/health` | Health check |

---

## 📄 License
MIT
