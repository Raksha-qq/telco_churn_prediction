# Telco Customer Churn Prediction

A machine learning project that predicts which telecom customers are likely to cancel their service, built in Google Colab with pandas and scikit-learn.

## Dataset
IBM's public Telco Customer Churn sample data: 7,043 customers, 21 columns. About 26.5% of customers churned, so the classes are imbalanced.

## What's inside
- Loading a CSV from the web with `pd.read_csv`
- Finding a hidden missing value (blank spaces in `TotalCharges`)
- Cleaning: dropped `customerID`, encoded the `Churn` target as 0/1
- Stratified 80/20 train/test split before any preprocessing
- A scikit-learn Pipeline: `SimpleImputer`, `StandardScaler`, `OneHotEncoder`
- Models: DummyClassifier (baseline), LogisticRegression, RandomForest
- Evaluation with confusion matrix, precision, and recall
- Handling imbalance with `class_weight="balanced"`
- Reading model coefficients to see what drives churn

## Results
| Model | Accuracy | Precision (churn) | Recall (churn) |
|---|---|---|---|
| Baseline (everyone stays) | 0.735 | - | 0.00 |
| Logistic Regression | 0.807 | 0.660 | 0.561 |
| Random Forest | 0.790 | 0.629 | 0.508 |
| Logistic Regression (balanced) | (your number) | (your number) | (your number) |

## Key findings
- Customers on two-year contracts and with longer tenure are much less likely to churn.
- Fiber optic internet customers churn more than DSL customers.
- Electronic check payment and streaming services are associated with higher churn.
- These are associations, not proven causes.

## Key lessons
- Accuracy is misleading on imbalanced data: a model that predicts "stays" for everyone scores 73.5%.
- Choose the metric that matches the business cost (here, recall for catching leavers).
- Split before filling or encoding to avoid data leakage.
- Hidden missing values can look like text (spaces, "?", "N/A").

## Tools
Python, pandas, scikit-learn, Google Colab

## How to run
Open `telco_churn.ipynb` in Google Colab and choose **Runtime → Run all**. The data loads directly from a public URL, so there's nothing to download.
