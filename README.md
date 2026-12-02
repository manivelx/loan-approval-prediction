<h1 align="center">Loan Approval Prediction</h1>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=18&duration=2800&pause=900&color=0F9D9A&center=true&vCenter=true&width=900&lines=PYTHON%20%20%C2%B7%20%20PANDAS%20%20%C2%B7%20%20SCIKIT-LEARN%20%20%C2%B7%20%20LOGISTIC-REGRESSION" alt="PYTHON, PANDAS, SCIKIT-LEARN, LOGISTIC-REGRESSION" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PYTHON-171717?style=for-the-badge&labelColor=0F9D9A" alt="PYTHON" />
  <img src="https://img.shields.io/badge/PANDAS-171717?style=for-the-badge&labelColor=0F9D9A" alt="PANDAS" />
  <img src="https://img.shields.io/badge/SCIKIT-LEARN-171717?style=for-the-badge&labelColor=0F9D9A" alt="SCIKIT LEARN" />
  <img src="https://img.shields.io/badge/LOGISTIC-REGRESSION-171717?style=for-the-badge&labelColor=0F9D9A" alt="LOGISTIC REGRESSION" />
</p>

<p align="center">
  <a href="https://github.com/manivelx">GITHUB</a> · <a href="https://manivelx.github.io">PORTFOLIO</a>
</p>

---

beginner-friendly classification project: predict whether a loan application will be **Approved** or **Rejected** from applicant and asset details, using Logistic Regression in scikit-learn.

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
