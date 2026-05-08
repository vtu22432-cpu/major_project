# ThyroAI — Thyroid Disease Classification System

> UCI Thyroid Dataset · 27 classes · 10 Models · FastAPI + HTML/CSS/JS

---

## 📁 Project Structure

```
ThyroAI/
├── backend/
│   ├── app.py              ← FastAPI routes
│   ├── models.py           ← Model loading + prediction
│   ├── preprocessor.py     ← Feature engineering pipeline
│   ├── run.py              ← Entry point
│   ├── model_results.json  ← Pre-computed metrics
│   └── saved_models/       ← Place .pkl model files here (optional)
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
└── requirements.txt
```

---

## 🚀 Quick Start (VS Code)

### Step 1 — Open project in VS Code
```
File → Open Folder → select ThyroAI/
```

### Step 2 — Create Python virtual environment
Open the VS Code terminal (`Ctrl+` ` `) and run:
```bash
cd backend
python -m venv venv
```

### Step 3 — Activate the environment
**Windows:**
```bash
venv\Scripts\activate
```
**Mac/Linux:**
```bash
source venv/bin/activate
```

### Step 4 — Install dependencies
```bash
pip install -r ../requirements.txt
```

### Step 5 — Start the backend
```bash
python run.py
```
You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### Step 6 — Open the frontend
In VS Code, right-click `frontend/index.html` → **Open with Live Server**

OR just open the file directly in your browser:
```
File → Open File → ThyroAI/frontend/index.html
```

---

## 🌐 API Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET | `/` | Health check |
| GET | `/docs` | Swagger UI |
| GET | `/models` | Model status |
| GET | `/model-results` | Performance metrics |
| POST | `/predict` | Single prediction |
| POST | `/batch-predict` | Bulk CSV prediction |
| POST | `/contact` | Contact form |

---

## 🤖 Adding Real Models

Place trained `.pkl` files in `backend/saved_models/`:

| File | Model |
|------|-------|
| `gradient_boosting.pkl` | Gradient Boosting |
| `random_forest.pkl` | Random Forest |
| `xgboost.pkl` | XGBoost |
| `lightgbm.pkl` | LightGBM |
| `catboost.pkl` | CatBoost |
| `extra_trees.pkl` | Extra Trees |
| `logistic_regression.pkl` | Logistic Regression |
| `dnn.pkl` | Deep Neural Network |
| `cnn_1d.pkl` | 1D CNN |
| `ensemble.pkl` | Ensemble |

If files are missing, the system automatically uses **dummy predictors** — no crashes.

---

## 📊 Model Performance (from training)

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Gradient Boosting | **88.88%** | 88.61% |
| LightGBM | 88.39% | 88.36% |
| Random Forest | 88.45% | 88.25% |
| Ensemble | 88.01% | 88.27% |
| XGBoost | 87.63% | 87.97% |

---

## ⚠️ Notes

- The system works without any `.pkl` files (fallback mode)
- For CORS in production, update `allow_origins` in `app.py`
- Not intended for clinical use — research/educational purposes only
