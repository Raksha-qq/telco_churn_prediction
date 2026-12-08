# Customer Churn Predictor

**Live demo:** (https://telcochurnprediction-rrm.streamlit.app/)

![App screenshot](app_screenshot.png)

## The problem
A telecom company loses about 26.5% of its customers. Retention offers cost money, so the question is: **which customers should we contact?** This project builds a model that ranks customers by churn risk, plus a small web app to use it.

## Result
Using assumed costs ($50 per retention offer, $150 expected value per saved customer), on 1,409 held-out customers:

| Strategy | Net value |
|---|---|
| Contact nobody | $0 |
| Contact everyone | about -$14,000 |
| Contact customers flagged by the model | about +$15,000 |

The model catches about 71% of the customers who leave, and about 54% of flagged customers really do leave. The dollar figures depend on my assumed costs, which I made up for illustration.

## Approach
- **Data:** IBM Telco Customer Churn sample dataset (7,043 customers, 21 columns, 26.5% churn).
- **Cleaning:** found hidden blank values in `TotalCharges` (new customers with tenure 0) and filled them with 0. Dropped `customerID`.
- **Pipeline:** `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside one scikit-learn Pipeline, fit on training data only to avoid leakage.
- **Evaluation:** stratified 80/20 split, then 5-fold cross-validation on the training set. The test set was used once at the end.
- **Models compared (5-fold CV):**

| Model | ROC-AUC | Recall (churn) | Precision (churn) |
|---|---|---|---|
| Logistic Regression (balanced) | 0.846 | 0.802 | 0.518 |
| Gradient Boosting (balanced) | 0.838 | 0.736 | 0.545 |

  The AUC difference is smaller than the fold-to-fold variation, so I chose Logistic Regression for being simpler and explainable.
- **Threshold:** tested cutoffs using a cost model. The best-value region was flat (about 0.5 to 0.65), so I used 0.6. On the test set, 0.6 and the default 0.5 were within noise of each other ($15,150 vs $14,950).

## What drives churn:
Logistic Regression coefficients suggest:
- **Lower churn:** two-year and one-year contracts, longer tenure, online security.
- **Higher churn:** fiber optic internet, electronic check payments, streaming services.

These are associations, not proven causes.

## Limitations
- The cost figures are assumptions, not real company data.
- `class_weight="balanced"` makes the scores a **risk ranking**, not true probabilities.
- Single dataset, no time dimension, so I can't tell how the model would hold up as customer behavior changes.
- No fairness check was done on features like gender or senior citizen status.

## Next steps 
Calibrate the probabilities, test on newer data, and add a fairness review.

## Run it yourself
- Notebook: open `telco_churn.ipynb` in Google Colab and choose **Runtime → Run all**.
- App locally: `pip install -r requirements.txt`, then `streamlit run app.py`.

## Tools
Python, pandas, scikit-learn, Streamlit, joblib, Google Colab
