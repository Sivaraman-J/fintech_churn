from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FinTech Churn Analytics", layout="wide")

# 1. Project paths
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data/processed/fintech_cleaned.csv"
PRED_PATH = ROOT / "data/predictions/customer_churn_predictions.csv"
EDA_DIR = ROOT / "reports/eda"
ML_DIR = ROOT / "reports/ml"
FIGURE_DIR = ROOT / "reports/figures"
MODEL_PATH = ROOT / "models/best_model.joblib"
META_PATH = ROOT / "models/model_metadata.json"


# 2. Load saved files. Cache avoids reading the same file on every interaction.
@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def read_report(path):
    if path.exists():
        return load_csv(path)
    st.warning(f"Missing {path.name}. Run the relevant notebook and try again.")
    return None


def show_figure(filename):
    path = FIGURE_DIR / filename
    if path.exists():
        st.image(str(path), use_container_width=True)


def show_table(data):
    st.dataframe(data, use_container_width=True, hide_index=True)


def readable(name):
    return name.replace("_", " ").title()


# 3. Sidebar navigation
st.sidebar.title("FinTech Analytics")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Exploratory Data Analysis", "Model Evaluation",
     "Customer Risk Report", "Predict Churn", "Business Insights"]
)
st.sidebar.caption("GUVI Data Science • 90-day churn prediction")

# Overview
if page == "Overview":
    st.title("FinTech Customer Churn Analytics")
    st.caption("Savings account dormancy and customer retention")
    df = read_report(DATA_PATH)

    if df is not None:
        total = len(df)
        churned = int(df["churn_90d"].sum())
        rate = 100 * churned / total if total else 0

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total customers", f"{total:,}")
        col2.metric("Churned", f"{churned:,}")
        col3.metric("Non-churned", f"{total - churned:,}")
        col4.metric("Observed churn rate", f"{rate:.2f}%")

        st.subheader("Customer churn distribution")
        counts = pd.DataFrame({"Status": ["Non-churn", "Churn"],
                               "Customers": [total - churned, churned]})
        st.bar_chart(counts.set_index("Status"))
        st.info("The target is imbalanced. Accuracy alone cannot tell us how well churners are detected.")
        st.subheader("Project objective")
        st.write("Identify customers at risk of churn within 90 days and help the business prioritize customer engagement and retention.")
        st.subheader("Cleaned data preview")
        show_table(df.head(10))
        st.caption("Missing numerical and categorical values are handled by the fitted ML preprocessing pipeline.")

# Exploratory data analysis
elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")
    segments = read_report(EDA_DIR / "segment_churn_summary.csv")

    if segments is not None:
        st.subheader("Observed churn by customer segment")
        feature_names = segments["feature"].drop_duplicates().tolist()
        feature = st.selectbox("Choose a feature", feature_names, format_func=readable)
        selected = segments[segments["feature"] == feature].copy()
        selected = selected.sort_values("churn_rate_pct", ascending=False)
        selected["segment"] = selected["segment"].astype(str)
        st.bar_chart(selected.set_index("segment")["churn_rate_pct"])
        st.caption("Chart shows observed churn rate (%) within each segment, not customer counts.")
        columns = ["segment", "customer_count", "churn_count",
                   "churn_rate_pct", "churn_lift"]
        show_table(selected[columns].round(2))
        eligible = selected[(selected["customer_count"] >= 100) &
                            (selected["segment"] != "Unknown")]
        if not eligible.empty:
            top = eligible.iloc[0]
            st.info(f"Highest observed rate among known groups with at least 100 customers: "
                    f"{top['segment']} — {top['churn_rate_pct']:.2f}% "
                    f"({int(top['churn_count']):,} churners among "
                    f"{int(top['customer_count']):,} customers).")
        st.caption("Churn patterns describe associations, not causal effects.")

    st.subheader("Explore saved EDA charts")
    charts = {
        "Demographics": "eda_demographics.png",
        "Account characteristics": "eda_account_characteristics.png",
        "Financial behavior": "eda_financial_behaviour.png",
        "Engagement and service": "eda_engagement_service.png",
        "Savings goal and auto-save": "eda_goal_autosave.png",
        "Churn vs non-churn (numerical)": "eda_churn_numeric_boxplots.png",
        "Correlation heatmap": "eda_correlation_heatmap.png",
        "Target correlations": "eda_target_correlations.png"
    }
    chart = st.selectbox("Choose chart", list(charts))
    show_figure(charts[chart])

# Model evaluation
elif page == "Model Evaluation":
    st.title("Machine Learning Model Evaluation")
    if META_PATH.exists():
        with open(META_PATH, encoding="utf-8") as file:
            metadata = json.load(file)
        st.success(f"Selected model: {metadata['selected_model']}")
        st.caption(f"Selected classification threshold: {metadata['high_threshold']:.2f}")
    st.subheader("Validation model comparison")
    comparison = read_report(ML_DIR / "validation_model_comparison.csv")
    if comparison is not None:
        show_table(comparison.round(4))
        st.bar_chart(comparison.set_index("model")["pr_auc_ap"])
        st.caption("AP (Average Precision) was used to select the model because churn is the minority class.")
    st.subheader("Final holdout test performance")
    metrics = read_report(ML_DIR / "test_metrics.csv")
    if metrics is not None:
        final = metrics[metrics["decision"] == "Optimized F1"]
        if not final.empty:
            result = final.iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Accuracy", f"{result['accuracy']:.2%}")
            c2.metric("Precision", f"{result['precision']:.2%}")
            c3.metric("Recall", f"{result['recall']:.2%}")
            c4, c5, c6 = st.columns(3)
            c4.metric("F1-score", f"{result['f1']:.4f}")
            c5.metric("ROC-AUC", f"{result['roc_auc']:.4f}")
            c6.metric("Average Precision", f"{result['pr_auc_ap']:.4f}")
        show_table(metrics.round(4))
    st.caption("Test data was not used for model or threshold selection.")
    left, right = st.columns(2)
    with left:
        show_figure("ml_test_confusion_matrix.png")
    with right:
        show_figure("ml_threshold_optimization.png")
    show_figure("ml_test_curves.png")
    st.subheader("Predictive feature importance")
    importance = read_report(ML_DIR / "permutation_importance.csv")
    if importance is not None:
        show_table(importance.round(5))
        show_figure("ml_feature_importance.png")
    st.info("The model can help prioritize retention, but does not detect every churner.")

# Customer risk report
elif page == "Customer Risk Report":
    st.title("Customer Risk Report")
    predictions = read_report(PRED_PATH)
    if predictions is not None:
        st.caption("Holdout test records are selected by default. Development records are not independent evaluation results.")
        split = st.selectbox("Data split", ["test", "All", "train", "validation"])
        data = predictions if split == "All" else predictions[predictions["data_split"] == split]
        if split != "test":
            st.warning("This selection contains development records. Do not use it as a holdout performance measure.")

        summary = data.groupby("predicted_risk")["actual_churn_90d"].agg(
            customer_count="size", observed_churn_count="sum"
        ).reindex(["Low", "Medium", "High"], fill_value=0)
        summary["observed_churn_rate_pct"] = (
            100 * summary["observed_churn_count"] /
            summary["customer_count"].replace(0, float("nan"))
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Low risk", f"{summary.loc['Low', 'customer_count']:,}")
        c2.metric("Medium risk", f"{summary.loc['Medium', 'customer_count']:,}")
        c3.metric("High risk", f"{summary.loc['High', 'customer_count']:,}")
        st.bar_chart(summary["observed_churn_rate_pct"])
        st.caption("Observed churn rate (%) by predicted risk category.")
        show_table(summary.reset_index().round(2))

        st.subheader("Filter customer predictions")
        risk = st.multiselect("Risk categories", ["Low", "Medium", "High"], default=["High"])
        search = st.text_input("Search customer ID")
        filtered = data[data["predicted_risk"].isin(risk)].copy()
        if search.strip():
            filtered = filtered[filtered["customer_id"].astype(str).str.contains(
                search.strip(), case=False, regex=False)]
        filtered = filtered.sort_values("churn_probability", ascending=False)
        st.write(f"Matching customers: {len(filtered):,}")
        show_table(filtered.head(500).round({"churn_probability": 4}))
        st.caption("Preview shows up to 500 records. Download includes all matching records.")
        st.download_button("Download filtered predictions", filtered.to_csv(index=False),
                           file_name="filtered_churn_predictions.csv", mime="text/csv")

# Individual customer prediction
elif page == "Predict Churn":
    st.title("Predict Customer Churn")
    st.write("Enter customer information to estimate 90-day churn risk.")
    if not MODEL_PATH.exists() or not META_PATH.exists():
        st.error("Model files are missing. Run 03_machine_learning.ipynb first.")
        st.stop()

    with open(META_PATH, encoding="utf-8") as file:
        metadata = json.load(file)
    categories = metadata["category_options"]

    with st.form("customer_form"):
        st.subheader("Customer and account details")
        a, b, c = st.columns(3)
        age = a.number_input("Age (years)", min_value=18, max_value=75, value=36)
        region = b.selectbox("Region", categories["region"])
        employment = c.selectbox("Employment type", categories["employment_type"])
        income = a.number_input("Annual income (INR)", min_value=0.0, value=52000.0, step=1000.0)
        tenure = b.number_input("Account tenure (months)", min_value=1, value=36)
        plan = c.selectbox("App plan", categories["app_plan"])

        st.subheader("Transactions and savings")
        a, b, c = st.columns(3)
        transactions = a.number_input("Monthly transactions", min_value=0, value=8)
        spend = b.number_input("Monthly spend (INR)", min_value=0.0, value=700.0)
        balance = c.number_input("Average balance (INR)", min_value=0.0, value=7400.0)
        goal = a.selectbox("Has a savings goal?", ["Yes", "No"])
        auto_save = b.selectbox("Auto-save enabled?", ["Yes", "No"])

        st.subheader("Service and engagement")
        a, b, c = st.columns(3)
        failed = a.number_input("Failed payments (last 6 months)", min_value=0, value=0)
        tickets = b.number_input("Support tickets (last 6 months)", min_value=0, value=0)
        login = c.number_input("Days since last login", min_value=0, value=9)
        submitted = st.form_submit_button("Predict churn risk", type="primary")
    st.caption("Use realistic values consistent with the dataset. Defaults are examples, not actual customer information.")

    if submitted:
        customer = pd.DataFrame([{
            "age": age, "region": region, "employment_type": employment,
            "annual_income_inr": income, "account_tenure_months": tenure,
            "app_plan": plan, "monthly_transactions": transactions,
            "monthly_spend_inr": spend, "average_balance_inr": balance,
            "failed_payments_6m": failed, "support_tickets_6m": tickets,
            "days_since_last_login": login, "has_savings_goal": int(goal == "Yes"),
            "auto_save_enabled": int(auto_save == "Yes")
        }])
        customer = customer[metadata["feature_columns"]]

        try:
            model = load_model(MODEL_PATH)
            probability = float(model.predict_proba(customer)[0, 1])
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info("Use the same library versions as the training environment.")
            st.stop()

        if probability >= metadata["high_threshold"]:
            risk = "High"
        elif probability >= metadata["medium_threshold"]:
            risk = "Medium"
        else:
            risk = "Low"

        c1, c2, c3 = st.columns(3)
        c1.metric("Estimated churn probability", f"{probability:.2%}")
        c2.metric("Risk category", risk)
        c3.metric("Predicted class", "Churn" if risk == "High" else "Non-churn")
        st.progress(probability)
        action = metadata["risk_actions"][risk]
        if risk == "High":
            st.error(action)
        elif risk == "Medium":
            st.warning(action)
        else:
            st.success(action)
        st.caption(f"Medium threshold: {metadata['medium_threshold']:.1%} | "
                   f"High threshold: {metadata['high_threshold']:.1%}")
        st.info("This is an uncalibrated model estimate for retention prioritization, not a guaranteed outcome.")

# Business insights
else:
    st.title("Business Insights and Recommendations")
    recommendations = read_report(EDA_DIR / "retention_recommendations.csv")
    if recommendations is not None:
        st.subheader("Priority customer segments from EDA")
        show_table(recommendations.round(2))
        st.caption("Observed associations in historical data; not proven causal relationships.")
    st.subheader("Suggested retention strategies")
    st.markdown("""
- **Failed payments:** investigate transaction failures and help customers resolve them.
- **Support tickets:** prioritize unresolved cases and improve response quality.
- **Login inactivity:** offer relevant engagement reminders and assistance.
- **Short account tenure:** improve onboarding and explain useful savings features.
- **High-risk customers:** prioritize personalized support; evaluate the effectiveness of interventions.
""")
    st.subheader("Model limitations")
    st.markdown("""
- The dataset is imbalanced and the model misses some actual churners.
- The medium-risk boundary is a demonstration assumption.
- Estimated probabilities are not separately calibrated.
- Time-based and external validation are needed before real-world deployment.
""")
    st.subheader("Conclusion")
    st.write("Combine observed churn patterns with model-estimated risk to prioritize customer retention, rather than using the model as the sole basis for decisions.")
