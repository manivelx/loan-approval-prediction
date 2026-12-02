# ◈ Loan Approval Prediction

A supervised-learning exercise that classifies loan applications as **Approved** or **Rejected** from applicant, income, credit and asset information.

## Dataset

The project uses `loan_data.csv`. The target is `loan_status` (Approved = 1, Rejected = 0).

| Feature group | Columns |
|---|---|
| Applicant | `no_of_dependents`, `education`, `self_employed` |
| Finance | `income_annum`, `loan_amount`, `loan_term` |
| Credit | `cibil_score` |
| Assets | residential, commercial, luxury and bank asset values |

The source CSV contains leading spaces in some column names and text values; the script strips them. A few negative residential-asset values are retained as supplied and should be treated as data-quality concerns, not silently corrected.

## Modelling sequence

1. Read and clean the CSV column names and categorical text.
2. Create a stratified 70/30 train/test split using `random_state=42`.
3. Apply numeric scaling and categorical one-hot encoding inside a single scikit-learn `Pipeline`.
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

## Implementation

- `loan_prediction.py` — data preparation, model pipeline, evaluation and example prediction.
- `loan_data.csv` — application records.
- `requirements.txt` — Python dependencies.

## What this experiment demonstrates

A practical classification workflow, categorical preprocessing, leakage-aware model construction, and interpretation of evaluation metrics beyond accuracy.

The model is an educational baseline. Its predictions are not suitable for real lending decisions, and the dataset's quality and representativeness have not been established.
