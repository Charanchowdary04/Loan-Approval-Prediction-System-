# Loan Approval Prediction System

A compact ML + web project: full data science pipeline (7 stages) feeding a
Flask login app that predicts loan approval.

## Pipeline (`ml_pipeline.py`)

| # | Stage | What it does | Output |
|---|-------|---------------|--------|
| 1 | Data Collection | Reads `data.csv` (50,000 rows) | Raw DataFrame |
| 2 | Data Cleaning | Drops duplicates/nulls, fixes dtypes | `reports/clean_data.csv` |
| 3 | EDA | Histograms, correlation heatmap, box plots | 4 PNGs in `reports/` |
| 4 | Feature Engineering | Label encoding (categoricals) + StandardScaler (numerics) | ML-ready train/test arrays |
| 5 | Model Building | Logistic Regression, Decision Tree, Random Forest | 3 trained models |
| 6 | Evaluation | Accuracy, Precision, Recall, F1, Confusion Matrix per model | `reports/model_comparison_metrics.csv` + 3 confusion-matrix PNGs |
| 7 | Visualization | Model comparison bar chart, feature importance chart, Power BI-ready CSV export | `reports/model_comparison_chart.png`, `reports/feature_importance.png`, `reports/powerbi_export.csv` |

Run it:
```bash
pip install -r requirements.txt
python ml_pipeline.py
```

### Results on this dataset
| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Random Forest** (best) | 0.897 | 0.891 | 0.927 | **0.909** |
| Decision Tree | 0.876 | 0.870 | 0.910 | 0.890 |
| Logistic Regression | 0.841 | 0.846 | 0.870 | 0.858 |

The pipeline automatically picks the highest-F1 model and saves it to
`model/loan_model_v2.pkl` for the web app to use.

### Power BI
`reports/powerbi_export.csv` contains the test set with actual status,
predicted status, and approval probability, in plain decoded columns —
ready to import into Power BI (or Excel) to build a dashboard: approval
rate by occupation, credit score bands, model accuracy over time, etc.

## Web App (`app.py`)

```
loan_app/
├── ml_pipeline.py          # Stages 1-7 (run this first)
├── app.py                  # Flask app: login + prediction dashboard
├── data.csv                # Source data (your uploaded CSV)
├── model/
│   └── loan_model_v2.pkl   # Best model + scaler + encoders (from pipeline)
├── reports/                 # All EDA charts, metrics, confusion matrices, PBI export
├── templates/
│   ├── login.html
│   ├── register.html
│   └── dashboard.html      # Prediction form + result panel
├── static/style.css
└── requirements.txt
```

### Run the app
```bash
python ml_pipeline.py   # generates model/loan_model_v2.pkl (if not already run)
python app.py
```
Open **http://127.0.0.1:5000** → register → log in → fill the applicant
form → get APPROVED / REJECTED with a confidence %. The result panel
also names which model produced it.

## Auth
- Passwords hashed with Werkzeug (`generate_password_hash`).
- Users stored in local `users.db` (SQLite), auto-created on first run.
- Session-based login; `/dashboard` protected by a `login_required` decorator.

## Notes
- Demo/learning project — not production-grade credit decisioning.
- Change `app.secret_key` in `app.py` before any real deployment.
- Re-run `ml_pipeline.py` any time to retrain on updated data.
