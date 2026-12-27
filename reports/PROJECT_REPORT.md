# Project Report
## FinTech Savings Account Dormancy and Customer Churn Prediction Using Machine Learning

**Prepared by:** Sivaraman  
**Course:** GUVI Data Science  
**Implementation:** Python 3.12, Pandas, Scikit-learn, Streamlit

## 1. Abstract

This project develops a classification model to estimate the risk of savings account customer churn within 90 days. The GUVI-provided dataset includes 100,000 customers, 17 columns and 5,000 churned customers. The work includes data cleaning, exploratory data analysis, model development, model evaluation, threshold optimization, risk categorization and a Streamlit application. Logistic Regression with logarithmic transformation achieved the highest validation Average Precision of 0.1712 among five configurations. On the held-out test set, its optimized classification threshold of 0.13 produced a recall of 26.50%, precision of 22.51%, ROC-AUC of 0.7376 and Average Precision of 0.1894. The High-risk group had an observed churn rate of 22.51%, compared with 5% overall. Results suggest a useful customer prioritization approach, although the model misses many churners and requires further validation.

## 2. Business problem and objective

Savings account customers may become less active or stop using a FinTech platform. The goal is to identify customers with higher estimated risk of churn and support early retention efforts. The project aims to understand customer behavior, identify predictive factors, compare classification models, estimate risk and present results in an interactive dashboard.

## 3. Dataset and data dictionary

The dataset was provided by GUVI. There are 100,000 rows and 17 columns. The binary target is churn_90d. The population contains 95,000 non-churners and 5,000 churners.

| Column | Description |
|---|---|
| customer_id | Customer identifier |
| age | Age in years |
| region | Geographic region |
| employment_type | Employment category |
| annual_income_inr | Estimated annual income |
| account_tenure_months | Months since account opening |
| app_plan | Application subscription plan |
| risk_segment | Existing risk category |
| monthly_transactions | Monthly transaction count |
| monthly_spend_inr | Monthly spending |
| average_balance_inr | Average savings balance |
| failed_payments_6m | Failed payments over six months |
| support_tickets_6m | Support tickets over six months |
| days_since_last_login | Login inactivity |
| has_savings_goal | Savings goal flag |
| auto_save_enabled | Automatic savings flag |
| churn_90d | Target: 0 = non-churn, 1 = churn |

## 4. Data cleaning and preprocessing

The data was checked for duplicates, missing values, invalid observations, data types and outliers.

| Check | Finding or action |
|---|---|
| Original records | 100,000 |
| Exact duplicate rows | 0 |
| Invalid/suspicious ages | 150 replaced by missing values using the project age range (18–75) |
| Suspicious login values | 12 replaced by missing values based on the project's validity checks |
| Original missing cells | 20,301 |
| Missing cells after validity corrections | 20,463 |
| Retained records | 100,000 |

Missing values were preserved at this stage for train-only imputation during ML. The age range and suspicious-login policy are analytical assumptions, not verified business rules. Potentially valid extreme financial observations were retained; log transformation was later evaluated. Median imputation was selected for numerical data because of skewness and extreme values; most-frequent imputation was applied to categorical columns. Preprocessing was fitted on training data only.

## 5. Exploratory data analysis

EDA studied overall churn, demographics, account characteristics, financial behavior, transaction activity, savings goals, auto-save usage and engagement/service indicators. Observed churn rates were calculated as churn count divided by customer count within the relevant segment. Pearson and Spearman correlation were also calculated for numerical and binary variables.

| Segment | Customers | Churners | Observed churn rate | Lift over baseline |
|---|---:|---:|---:|---:|
| 3+ failed payments | 1,854 | 457 | 24.65% | 4.93 |
| 3+ support tickets | 3,043 | 532 | 17.48% | 3.50 |
| Login inactivity 31–90 days | 2,044 | 240 | 11.74% | 2.35 |
| Tenure 1–6 months | 8,362 | 767 | 9.17% | 1.83 |

These are observed associations; the analysis does not prove that the features cause churn.

![Engagement and service analysis](figures/eda_engagement_service.png)

![Correlation analysis](figures/eda_correlation_heatmap.png)

## 6. Feature selection and data splitting

The model uses 14 inputs. Customer ID was excluded because it is an identifier; the existing risk segment was excluded because its origin and timing are unclear and may introduce leakage. The target variable is not used as an input. The dataset was first split 80:20 into development and test data, and development data was then split 80:20 into training and validation.

| Split | Records | Churners | Churn rate |
|---|---:|---:|---:|
| Training | 64,000 | 3,200 | 5% |
| Validation | 16,000 | 800 | 5% |
| Testing | 20,000 | 1,000 | 5% |

Stratification preserved the target proportion. The test set was kept separate from model and threshold selection. Random state 42 was used for reproducibility.

Numerical preprocessing uses median imputation and standardization for Logistic Regression. Categorical data uses most-frequent imputation and one-hot encoding. Binary features pass through unchanged. Tree models use imputation and encoding without scaling. A log1p experiment was applied to annual income, monthly spend, average balance and days since last login. Scikit-learn pipelines combine these preprocessing steps with model fitting.

## 7. Model development and selection

Three classification algorithms were evaluated across five experiments: Logistic Regression, Logistic Regression with log transformation, Logistic Regression with balanced class weights, Random Forest and Extra Trees. The two tree models used 80 trees, maximum depth 12 and minimum leaf size 10. Class weights were evaluated to address imbalance. No oversampling or SMOTE was used.

| Validation model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| LR (Log) | 95.04% | 66.67% | 1.50% | 0.0293 | 0.7210 | 0.1712 |
| LR | 95.00% | 50.00% | 1.63% | 0.0315 | 0.7214 | 0.1628 |
| LR (Balanced) | 69.69% | 9.82% | 61.88% | 0.1695 | 0.7242 | 0.1625 |
| Extra Trees | 95.00% | 0.00% | 0.00% | 0.0000 | 0.7102 | 0.1605 |
| Random Forest | 95.00% | 0.00% | 0.00% | 0.0000 | 0.7057 | 0.1567 |

The above class-based metrics use the default 0.50 threshold. Average Precision (AP) was prioritized because the positive class represents only 5% of records. A random-ranking baseline AP is approximately 0.05. Logistic Regression with log transformation achieved the highest validation AP. AP is a precision-recall summary rather than trapezoidal PR-AUC.

![Model comparison](figures/ml_model_comparison.png)

## 8. Threshold optimization and final evaluation

The selected model's validation probabilities were evaluated at thresholds from 0.01 to 0.99. The threshold of 0.13 maximized validation F1-score (0.2201). This threshold is a statistical trade-off, not an optimized retention cost.

| Test metric | Default (0.50) | Optimized (0.13) |
|---|---:|---:|
| Accuracy | 95.06% | 91.77% |
| Precision | 65.00% | 22.51% |
| Recall | 2.60% | 26.50% |
| F1-score | 0.0500 | 0.2435 |
| ROC-AUC | 0.7376 | 0.7376 |
| Average Precision | 0.1894 | 0.1894 |

The probability-based ranking metrics remain unchanged because threshold optimization changes only the class decision, not the model's probability estimates.

| Actual / Predicted | Non-churn | Churn |
|---|---:|---:|
| Non-churn | 18,088 | 912 |
| Churn | 735 | 265 |

At the default threshold only 26 churners were detected. The selected threshold detects 265, an improvement of approximately 10.2 times in detected positives, with more false alerts. The model still misses 735 of 1,000 actual churners.

![Threshold optimization](figures/ml_threshold_optimization.png)

![Final test confusion matrix](figures/ml_test_confusion_matrix.png)

![ROC and precision-recall curves](figures/ml_test_curves.png)

## 9. Feature importance

Permutation importance was calculated on a stratified 8,000-record validation sample with two repetitions and Average Precision as the scoring measure.

| Feature | Mean AP decrease |
|---|---:|
| Failed payments (6 months) | 0.06227 |
| Account tenure | 0.05478 |
| Support tickets (6 months) | 0.03592 |
| Days since last login | 0.00875 |

The model depends most on the payment, tenure, support and login features. The results agree broadly with EDA. Importance does not establish causality.

![Feature importance](figures/ml_feature_importance.png)

## 10. Risk categorization and business recommendations

Scores were generated for the full dataset and exported to customer_churn_predictions.csv. The export identifies each record's train, validation or test split. The following risk summary uses only held-out test records.

| Risk | Probability boundary | Customers | Actual churners | Observed churn rate |
|---|---|---:|---:|---:|
| Low | Below 6.5% | 15,713 | 458 | 2.91% |
| Medium | 6.5% to below 13% | 3,110 | 277 | 8.91% |
| High | At least 13% | 1,177 | 265 | 22.51% |

The High-risk group represents 5.89% of the test customers and contains 26.5% of actual churners. Its observed churn rate is approximately 4.5 times the overall rate. The medium boundary is half the high threshold, chosen as a demonstration rule.

Recommended actions:
- Investigate repeat payment failures and provide resolution assistance.
- Prioritize unresolved support requests.
- Offer relevant reminders and assistance to inactive users.
- Improve onboarding for customers with shorter tenure.
- Use risk scores to guide personalized retention outreach, then measure cost and intervention effectiveness.

## 11. Streamlit implementation

The fitted pipeline is stored in best_model.joblib and its expected input columns, risk thresholds and library versions are stored in model_metadata.json. The application has six sections: Overview, Exploratory Data Analysis, Model Evaluation, Customer Risk Report, Predict Churn and Business Insights.

The Streamlit form accepts all 14 features, applies the saved pipeline, calculates the estimated churn probability, assigns risk and displays a recommended action. The risk report supports filtering, customer ID searching and downloading matching predictions. The application reads exported CSV files and figures without SQL or PySpark.

Local screenshots from the project execution demonstrate a Medium-risk prediction (6.72%) and High-risk prediction (14.11%), consistent with the 6.5% and 13% thresholds.

## 12. Limitations and future work

The project demonstrates a local educational prototype. The dataset is imbalanced and the optimized classifier misses nearly three quarters of churners. Its scores have not been separately calibrated. The medium boundary is illustrative, and the chosen threshold has not been optimized for costs or return on retention interventions. Development scores are not independent evaluations. A random split does not verify chronological generalization, and the availability of inputs before the target period needs confirmation.

Future improvements include stratified cross-validation, hyperparameter tuning, probability calibration, cost-sensitive threshold selection, longitudinal behavior features and time-based or external validation. Any real deployment requires data governance, monitoring and evaluation of retention outcomes.

## 13. Conclusion

The project completes a machine learning workflow using GUVI's customer dataset, Pandas analysis, Scikit-learn classification and Streamlit visualization. The selected model offers useful risk prioritization: customers classified as High risk show a markedly higher observed churn rate. However, the model is not a replacement for business judgment, and additional validation is needed before production use.

## 14. Project references

- GUVI FinTech project orientation and provided dataset.
- 01_data_cleaning.ipynb, 02_eda.ipynb and 03_machine_learning.ipynb.
- Saved EDA summaries and figures in reports/eda and reports/figures.
- Saved validation and test metrics in reports/ml.
