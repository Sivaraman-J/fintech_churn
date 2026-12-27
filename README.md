# FinTech Savings Account Dormancy and Customer Churn Prediction

A GUVI Data Science project to identify savings account customers who are likely to churn within the next 90 days, using historical customer data, machine learning and an interactive Streamlit dashboard.

## Business problem

FinTech customers may gradually reduce account activity and eventually stop using the platform. Identifying at-risk customers early can help the business prioritize support, engagement and retention efforts.

## Dataset

- Source: GUVI-provided project dataset (fintech_savings_dormancy.csv).
- Records: 100,000 customers.
- Columns: 17.
- Target: `churn_90d` (0 = non-churn, 1 = churn).
- Churned customers: 5,000 (5%); non-churned customers: 95,000 (95%).

The class distribution is imbalanced, so accuracy alone is not sufficient to evaluate the model.

## Tools and technologies

Python 3.12, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Jupyter notebooks, Streamlit and Git.

## Project workflow

1. **Data cleaning:** checked duplicates, missing values, data types, invalid ages, suspicious login values and outliers. Retained all 100,000 customers.
2. **EDA:** analyzed demographic, account, financial, savings and engagement features; compared observed churn rates and correlations.
3. **Machine learning:** excluded customer ID, the pre-existing risk segment (unknown provenance) and target from the input features. Used 14 inputs, stratified train/validation/test splitting, median/mode imputation, one-hot encoding and scaling for logistic regression.
4. **Model comparison:** evaluated five experiments using three classification algorithms. Selected the model with the highest validation Average Precision (AP).
5. **Threshold optimization:** selected 0.13 by maximizing validation F1-score. Evaluated the selected model on the held-out test set.
6. **Risk prediction:** generated customer-level scores and Low, Medium and High risk categories. Saved the fitted pipeline and metadata for Streamlit.
7. **Streamlit:** built a dashboard for EDA, evaluation, customer risk reporting, individual prediction and business recommendations.

## Key EDA findings

| Customer segment | Observed churn rate |
|---|---:|
| Overall population | 5.00% |
| Three or more failed payments (6 months) | 24.65% |
| Three or more support tickets (6 months) | 17.48% |
| Last login 31–90 days ago | 11.74% |
| Account tenure 1–6 months | 9.17% |

These findings describe associations rather than cause and effect.

![Service and engagement analysis](reports/figures/eda_engagement_service.png)

## Model comparison

Validation results at the default classification threshold of 0.50:

| Model | Average Precision | ROC-AUC | Recall |
|---|---:|---:|---:|
| Logistic Regression (Log) | **0.1712** | 0.7210 | 1.50% |
| Logistic Regression | 0.1628 | 0.7214 | 1.63% |
| Logistic Regression (Balanced) | 0.1625 | 0.7242 | 61.88% |
| Extra Trees | 0.1605 | 0.7102 | 0.00% |
| Random Forest | 0.1567 | 0.7057 | 0.00% |

The log-transformed Logistic Regression achieved the best validation AP among the tested configurations. AP summarizes the precision-recall curve; it is not trapezoidal PR-AUC.

![Validation model comparison](reports/figures/ml_model_comparison.png)

### Final test performance

Selected model: Logistic Regression with log transformation.

| Metric | Default threshold (0.50) | Optimized threshold (0.13) |
|---|---:|---:|
| Accuracy | 95.06% | 91.77% |
| Precision | 65.00% | 22.51% |
| Recall | 2.60% | 26.50% |
| F1-score | 0.0500 | 0.2435 |
| ROC-AUC | 0.7376 | 0.7376 |
| Average Precision | 0.1894 | 0.1894 |

At the selected threshold, the model correctly detected 265 of the 1,000 actual churners in the 20,000-record test set, compared with 26 at the default threshold.

![Test confusion matrix](reports/figures/ml_test_confusion_matrix.png)

The threshold reflects the highest validation F1-score, not an independently optimized business cost.

### Important predictive features

Permutation importance identified failed payments, account tenure, support tickets and days since last login as the leading predictive features.

## Customer risk identification

| Predicted risk | Estimated churn probability | Test customers | Observed churn rate |
|---|---|---:|---:|
| Low | Below 6.5% | 15,713 | 2.91% |
| Medium | 6.5% to below 13% | 3,110 | 8.91% |
| High | 13% or above | 1,177 | 22.51% |

The predicted High-risk group has an observed churn rate approximately 4.5 times the overall test-set churn rate. The Medium-risk boundary is a demonstration assumption.

## Streamlit application

The application contains six pages:

- Overview: customer counts and churn rate.
- Exploratory Data Analysis: interactive segment and chart selection.
- Model Evaluation: comparison, metrics and feature importance.
- Customer Risk Report: filter/search predictions and download CSV.
- Predict Churn: enter customer details and estimate churn risk.
- Business Insights: retention recommendations and limitations.

## Project structure

```text
fintech_churn/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/fintech_savings_dormancy.csv
│   ├── processed/fintech_cleaned.csv
│   └── predictions/customer_churn_predictions.csv
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   └── 03_machine_learning.ipynb
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
└── reports/
    ├── PROJECT_REPORT.md
    ├── eda/
    ├── figures/
    └── ml/
```

Customer-level data files are kept local by default. Obtain the original dataset from the authorized GUVI course source and place it in `data/raw/`. Generated data and model files can be reproduced by running the notebooks in order. Only publish data if the course provider permits distribution.

## How to run locally (Windows CMD)

Clone or download the repository and open its root folder.

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Select the project's virtual environment as the Jupyter kernel in VS Code. Run these notebooks in order:

1. `notebooks/01_data_cleaning.ipynb`
2. `notebooks/02_eda.ipynb`
3. `notebooks/03_machine_learning.ipynb`

Run the app from the project root:

```cmd
python -m streamlit run app.py
```

Open http://localhost:8501. Use the same library versions as the training environment when loading the saved Joblib pipeline. Only load trusted model files.

## Business recommendations

- Investigate repeated failed payments.
- Resolve service issues and prioritize recurring support tickets.
- Engage inactive customers with relevant reminders or assistance.
- Improve onboarding for customers with short account tenure.
- Focus personalized retention efforts on higher-risk customers and measure intervention effectiveness.

## Limitations and future improvements

- The model misses many actual churners and generates false alerts.
- The predicted probabilities are not separately calibrated.
- The medium-risk boundary is illustrative.
- The exported customer predictions include training and validation records; only the test subset represents held-out evaluation.
- Future work: stratified cross-validation, hyperparameter tuning, calibration, cost-based thresholds, longitudinal engagement features and time-based validation.
- The application is a local educational prototype, not a production decision system.

## Conclusion

The project demonstrates an end-to-end classification workflow, from data cleaning and EDA to model deployment. The model provides useful prioritization of potential churners, but should supplement business judgment rather than serve as the sole basis for customer decisions.

## Author

Sivaraman — GUVI Data Science Project
