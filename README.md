<p align="center">
  <img src="./readme-banner.svg" alt="Loan Approval Prediction — TABULAR PREPROCESSING · LOGISTIC REGRESSION · CLASSIFICATION" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Logistic_Regression-0F9D9A?style=for-the-badge&labelColor=171717" alt="Logistic Regression" />
  <img src="https://img.shields.io/badge/One-Hot_Encoding-34D399?style=for-the-badge&labelColor=171717" alt="One-Hot Encoding" />
  <img src="https://img.shields.io/badge/Column_Pipeline-FBBF24?style=for-the-badge&labelColor=171717" alt="Column Pipeline" />
  <img src="https://img.shields.io/badge/Stratified_Split-60A5FA?style=for-the-badge&labelColor=171717" alt="Stratified Split" />
  <img src="https://img.shields.io/badge/CIBIL_Features-A78BFA?style=for-the-badge&labelColor=171717" alt="CIBIL Features" />
</p>

<p align="center">
  <a href="https://github.com/manivelx">GITHUB</a> · <a href="https://manivelx.github.io">PORTFOLIO</a>
</p>

---

Beginner-friendly classification project: predict whether a loan application will be **Approved** or **Rejected** from applicant and asset details, using Logistic Regression in scikit-learn.

## Dataset

`loan_data.csv` has one row per application. Columns:

| Column | Meaning |
|---|---|
| `no_of_dependents` | Number of dependents |
| `education` | Graduate / Not Graduate |
| `self_employed` | Yes / No |
| `income_annum` | Annual income |
| `loan_amount`, `loan_term` | Amount requested and term |
| `cibil_score` | Credit score |
| `residential_assets_value`, `commercial_assets_value`, `luxury_assets_value`, `bank_asset_value` | Asset values |
| `loan_status` | Target: Approved (1) or Rejected (0) |

Data notes: text values and column names in the CSV have leading spaces, which the script strips. A few rows have a negative `residential_assets_value`, which looks like a data-entry issue and is left unchanged.

## Approach

1. Load the CSV and clean the spacing in names and text values.
2. Split 70/30 into train and test sets (stratified, `random_state=42`).
3. Build one scikit-learn `Pipeline`: scale the numeric columns, one-hot encode the two categorical columns, then fit Logistic Regression.
4. Evaluate on the test set with accuracy, a confusion matrix and a classification report.
5. Predict an example applicant and plot CIBIL score against approval.

Scaling and encoding sit inside the pipeline, so they are fitted on the training data only. The original version scaled the whole dataset before splitting, which lets test data leak into training.

## Run

```bash
pip install -r requirements.txt
python loan_prediction.py            # shows a chart at the end
python loan_prediction.py --no-plot  # text output only
```

The script finds `loan_data.csv` next to itself, so it works from any folder. Accuracy and the other metrics print when you run it.

## What I learned

- How a classification problem is set up from a raw CSV
- Why preprocessing belongs inside a pipeline
- Reading a confusion matrix and a classification report instead of accuracy alone
- Cleaning messy text data (stray spaces, odd values)

## Ideas to extend

- Compare with a decision tree or random forest
- Check feature coefficients to see what drives approvals
- Add class-weight handling if the Approved and Rejected counts are uneven
