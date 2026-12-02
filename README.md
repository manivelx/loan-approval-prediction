<p align="center">
  <img src="./logo.svg" width="96" height="96" alt="Loan approval decision" />
</p>
<h1 align="center">Loan Approval, Explained</h1>
<p align="center"><strong>A transparent classification baseline for tabular data.</strong></p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&labelColor=20232a&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&labelColor=20232a&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/scikit-learn-F7931E?style=for-the-badge&labelColor=20232a&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Logistic_Regression-159A87?style=for-the-badge&labelColor=20232a" alt="Logistic Regression" />
</p>


A supervised-learning example that predicts a loan-status label from applicant, financial, credit and asset features. Numeric scaling and categorical encoding stay inside a scikit-learn Pipeline to avoid fitting preprocessing on the test split.
## The data

The model reads `loan_data.csv` and predicts `loan_status` (Approved = 1, Rejected = 0).

| Feature family | Columns |
|---|---|
| Applicant | `no_of_dependents`, `education`, `self_employed` |
| Finance | `income_annum`, `loan_amount`, `loan_term` |
| Credit | `cibil_score` |
| Assets | Residential, commercial, luxury and bank asset values |

The source CSV contains leading spaces in some column names and text values; the script strips them. Some negative residential-asset values are retained as supplied and should be treated as data-quality concerns, not silently corrected.

## Modelling workflow

1. Read the CSV and clean column names and categorical text.
2. Create a stratified 70/30 train/test split with `random_state=42`.
3. Scale numeric features and one-hot encode categorical features inside one scikit-learn `Pipeline`.
4. Fit Logistic Regression on the training partition.
5. Evaluate the held-out partition with accuracy, a confusion matrix and a classification report.
6. Optionally plot CIBIL score against the predicted approval outcome.

Keeping preprocessing inside the pipeline prevents the test partition from influencing fitted scaling or encoding.

## Run it

```bash
pip install -r requirements.txt
python loan_prediction.py
python loan_prediction.py --no-plot
```

The script locates `loan_data.csv` relative to its own file, so it can be launched from another working directory.

## Project files

- `loan_prediction.py` — data preparation, model pipeline, evaluation and example prediction.
- `loan_data.csv` — application records.
- `requirements.txt` — Python dependencies.

## What this demonstrates

Mixed-type tabular preprocessing, a Logistic Regression baseline, leakage-aware model construction and evaluation beyond accuracy alone.

**Important:** This is an educational experiment. Its predictions are not suitable for real lending decisions, and the dataset's quality and representativeness have not been established.