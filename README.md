# Customer Churn Prediction & Retention Analysis

A compact end-to-end data-science project for predicting telecom customer churn and converting model scores into a practical retention priority list.

## Problem

Retention teams cannot contact every customer. The useful question is therefore not only *who is likely to churn?* but also *how many actual churners can be captured within a fixed outreach budget?*

This project trains three standard tabular classifiers, selects the best model on validation PR-AUC, tunes the classification threshold on validation data, evaluates once on a held-out test set, and ranks customers by churn probability for targeted retention.

## Data

The default dataset is **Iranian Churn** from the UCI Machine Learning Repository. It contains 3,150 telecom customers with 13 predictive attributes. Features are aggregated over the first nine months of a 12-month observation period; churn is measured at the end of month 12, leaving a three-month planning gap.

The project supports both numeric-only and mixed numeric/categorical churn tables, so the modeling code can also be reused with other churn datasets that contain a binary `Churn` field.

## Models

- Logistic Regression with balanced class weights
- Random Forest with balanced bootstrap samples
- XGBoost with positive-class weighting

## Evaluation

The pipeline reports:

- ROC-AUC
- PR-AUC
- Precision, recall and F1 at the validation-selected threshold
- Fraction of all churners captured when contacting the top 20% highest-risk customers
- Model-agnostic permutation importance

The train/validation/test split is stratified and deterministic (`random_state=42`). Model selection and threshold selection use validation data only; the test set is evaluated after those choices are fixed.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_analysis.py
```

Windows PowerShell activation:

```powershell
.venv\Scripts\Activate.ps1
```

## Outputs

A completed run creates:

- `results/model_comparison.csv`
- `results/metrics.json`
- `results/risk_ranked_customers.csv`
- `results/feature_importance.csv`
- `results/model_curves.png`
- `results/feature_importance.png`
- `results/churn_model.joblib`

No performance numbers are hard-coded in the repository. Every reported result is generated from the exact local data and package versions used for the run.

## Tests

```bash
pytest -q
```

## Project structure

```text
.
├── data/
│   └── README.md
├── results/
│   └── README.md
├── scripts/
│   ├── download_data.py
│   └── run_analysis.py
├── src/
│   ├── __init__.py
│   └── churn_pipeline.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

## Data citation

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. DOI: `10.24432/C5JW3Z`.

The dataset is distributed under CC BY 4.0. The source code in this repository is MIT licensed.
