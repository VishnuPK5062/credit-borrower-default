
# Borrower Default Likelihood (Logistic Regression)

A clean, reproducible Python project that estimates **borrower default probability** with **regularized Logistic Regression**.  
Includes data generation (synthetic), preprocessing with `ColumnTransformer`, model training with cross‑validated hyperparameter search, and thorough evaluation (ROC‑AUC, PR‑AUC, confusion matrix, calibration).

> Why Logistic Regression?
- Solid baseline for credit risk (interpretable coefficients, calibrated probabilities).
- Easy to regularize and deploy.
- Strong yardstick before moving to non‑linear models.

## Project Structure

```
borrower-default-logreg/
├─ src/
│  ├─ data.py               # Load/split data
│  ├─ features.py           # Preprocessing pipeline (numeric+categorical)
│  ├─ train.py              # Train & tune Logistic Regression
│  ├─ evaluate.py           # Evaluate and plot metrics
│  └─ utils.py              # Helper utilities
├─ scripts/
│  └─ generate_synthetic_data.py  # Create a realistic demo dataset
├─ models/                  # Saved pipeline(s) and metadata
├─ reports/
│  └─ figures/              # ROC, PR, Calibration, Confusion Matrix
├─ tests/                   # Minimal sanity tests
├─ data/                    # Place your CSV here (or use synthetic generator)
├─ requirements.txt
├─ README.md
└─ .gitignore
```

## Quickstart

> Requires Python 3.10+

1) **Install deps**
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2) **Generate sample data** (or replace with your real CSV)
```bash
python scripts/generate_synthetic_data.py --rows 20000 --out data/loans.csv
```

3) **Train**
```bash
python -m src.train --data data/loans.csv --target default --outdir models --use-smote
```

4) **Evaluate**
```bash
python -m src.evaluate --data data/loans.csv --target default --model models/best_pipeline.joblib --figdir reports/figures
```

Figures saved to `reports/figures/`:
- `roc_curve.png`
- `pr_curve.png`
- `confusion_matrix.png`
- `calibration_curve.png`

## Input Schema

Your CSV should be **row-per-loan** with a binary target column, default = {0,1}. Example columns used by the synthetic generator:

- `annual_income` (float)
- `debt_to_income` (float, 0–1)
- `credit_score` (int, 300–850)
- `loan_amount` (float)
- `interest_rate` (float, %)
- `term_months` (int, {36, 60})
- `employment_length` (int, years)
- `num_delinquencies` (int)
- `num_open_accounts` (int)
- `home_ownership` (categorical: RENT/OWN/MORTGAGE/OTHER)
- `purpose` (categorical: debt_consolidation, small_business, credit_card, home_improvement, other)
- `state` (categorical: US state code like CA, NY, TX, etc.)
- `default` (0/1)

Unseen columns will be passed through automatically; missing values handled with imputers.

## Reproducibility & Risk Notes

- Fixed `random_state` for splits and models.
- Class imbalance handled via `class_weight='balanced'` and optional `SMOTE`.
- **Model card**: see `models/metadata.json` after training for data split sizes, class ratios, and CV scores.

## Extend

- Swap Logistic Regression with Gradient Boosting or XGBoost.
- Add monotonic constraints or scorecards.
- Add drift monitoring & probability calibration on holdout.

MIT License. Contributions welcome.
