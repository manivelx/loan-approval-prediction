<p align="center"><img src="./logo.svg" width="76" alt="Loan decision shield mark" /></p>

<h1 align="center">Loan Approval, Explained</h1>
<p align="center"><strong>A supervised-learning baseline with a leakage-aware preprocessing pipeline.</strong></p>

This project classifies loan applications as **Approved** or **Rejected** using applicant, income, credit and asset information. It demonstrates how to prepare mixed tabular data, fit a baseline classifier and inspect its evaluation.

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