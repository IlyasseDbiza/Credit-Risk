# Credit Risk — Multi-Model Scoring & Explainability Platform

A full-stack credit risk decision-support system that trains **8 machine learning models** on loan application data, exposes them through a **FastAPI** backend, and presents the results in a **React** dashboard with explainability (SHAP) built in.

---

## Overview

The goal of the project is to predict the probability that a borrower will default on a loan. Rather than relying on a single model, it trains several classifiers in parallel and lets you compare their scores side-by-side for a given client. Each prediction comes with an **interpretable breakdown** of which features pushed the score up or down, powered by SHAP for tree-based models and coefficient contributions for logistic regression.

The frontend (French UI) shows:
- An **approval / refusal card** driven by logistic regression
- A **risk band** (high / medium / low) per model
- A **history** of analyzed clients with filter and sort
- A **detail modal** with all models, a bar chart, and a SHAP explainer

---

## Project Structure

```
.
├── credit_risk_dataset.csv      # Raw loan dataset (features + loan_status target)
├── dataset_with_id.csv          # Dataset enriched with client_id (generated after training)
├── requirements.txt             # Python dependencies
├── main.py                      # FastAPI backend — loads models, serves predictions & SHAP
├── train_model.py               # Train logistic regression → logreg_model.pkl
├── train_xgboost.py             # Train XGBoost → xgboost_model.pkl
├── train_randomforest.py        # Train Random Forest → randomforest_model.pkl
├── train_lightgbm.py            # Train LightGBM → lightgbm_model.pkl
├── train_gradientboosting.py    # Train Gradient Boosting → gradientboosting_model.pkl
├── train_extratrees.py          # Train Extra Trees → extratrees_model.pkl
├── train_decisiontree.py        # Train Decision Tree → decisiontree_model.pkl
├── train_adaboost.py            # Train AdaBoost → adaboost_model.pkl
├── train_bagging.py             # Train Bagging → bagging_model.pkl
└── credit-ui/                   # React frontend (Create React App)
    ├── src/
    │   └── App.js               # Main dashboard component
    └── package.json
```

---

## Models

| Model | Script | Output file |
|---|---|---|
| Logistic Regression | `train_model.py` | `logreg_model.pkl` |
| XGBoost | `train_xgboost.py` | `xgboost_model.pkl` |
| Random Forest | `train_randomforest.py` | `randomforest_model.pkl` |
| LightGBM | `train_lightgbm.py` | `lightgbm_model.pkl` |
| Gradient Boosting | `train_gradientboosting.py` | `gradientboosting_model.pkl` |
| Extra Trees | `train_extratrees.py` | `extratrees_model.pkl` |
| Decision Tree | `train_decisiontree.py` | `decisiontree_model.pkl` |
| AdaBoost | `train_adaboost.py` | `adaboost_model.pkl` |
| Bagging | `train_bagging.py` | `bagging_model.pkl` |

All models are trained on the same feature engineering pipeline (scikit-learn `Pipeline` with `ColumnTransformer`), ensuring fair comparison.

### Features used

Raw features from the dataset (person age, income, employment length, loan amount, interest rate, loan grade, etc.) are enriched with engineered ones:

- `loan_to_income` — loan amount relative to income
- `interest_burden` — interest rate × loan amount
- `emp_stability_ratio` — employment length / age
- `credit_age_ratio` — credit history length / age
- `rate_x_credit_age` — interest rate × credit history length
- `financial_pressure` — loan percent income × interest rate
- `loan_grade_ord` — ordinal encoding of loan grade (A–G)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| ML | scikit-learn, XGBoost, LightGBM, SHAP |
| Data | pandas, NumPy |
| Frontend | React 19, Create React App, Axios |

---

## Getting Started

### Prerequisites

- Python 3.9+
- Node.js 18+ and npm

---

### 1 — Install Python dependencies

```bash
pip install -r requirements.txt
```

---

### 2 — Train the models

Run the training scripts. `train_model.py` **must** run first because it also generates `dataset_with_id.csv` which the API needs.

```bash
python train_model.py
python train_xgboost.py
python train_randomforest.py
python train_lightgbm.py
python train_gradientboosting.py
python train_extratrees.py
python train_decisiontree.py
python train_adaboost.py
python train_bagging.py
```

Each script reads `credit_risk_dataset.csv`, applies the same preprocessing pipeline, and saves the fitted model as a `.pkl` file.

---

### 3 — Start the API

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.  
Interactive docs: `http://127.0.0.1:8000/docs`

#### Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/predict_all/{client_id}` | Scores a client across all loaded models, returns risk band, default probability, and a logistic regression card |
| GET | `/shap/{client_id}/{model_key}` | Returns SHAP (or contribution) values for a specific model and client |

---

### 4 — Start the frontend

```bash
cd credit-ui
npm install
npm start
```

Opens at `http://localhost:3000`. The app expects the API to be running on port `8000`.

---

## API Response Example

```json
{
  "client_id": 42,
  "avg_score": 23.4,
  "final_risk": "low",
  "card": {
    "decision": "Approved",
    "score": 23.4,
    "risk_factors": ["High interest rate", "Short credit history"],
    "protective_factors": ["Stable employment", "Low loan-to-income ratio"],
    "recommendations": ["Consider a lower loan amount to reduce financial pressure"]
  },
  "models": {
    "logreg": { "probability": 23.4, "risk": "low" },
    "xgboost": { "probability": 19.1, "risk": "low" },
    ...
  }
}
```

---

## Dataset

The project uses the [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) which contains loan application records with the following key columns:

| Column | Description |
|---|---|
| `person_age` | Borrower age |
| `person_income` | Annual income |
| `person_emp_length` | Employment length (years) |
| `loan_amnt` | Loan amount requested |
| `loan_int_rate` | Interest rate |
| `loan_grade` | Loan grade assigned by lender (A–G) |
| `loan_percent_income` | Loan amount as a share of income |
| `cb_person_cred_hist_length` | Credit history length |
| `loan_status` | Target — 1 = default, 0 = no default |

---

## License

This project is open source and available under the [MIT License](LICENSE).
