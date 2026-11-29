
import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path
from io import BytesIO


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AML Risk Scoring Engine",
    page_icon="⚖️",
    layout="wide"
)

st.title("AML Risk Scoring Engine")

st.markdown(
    """
    Calculate customer-level AML risk scores using a
    weighted combination of financial crime indicators.
    """
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_risk_indicators.csv"
)


# ============================================================
# 3. RISK FACTOR CONFIGURATION
# ============================================================

RISK_WEIGHTS = {
    "frequency_risk": 0.15,
    "structuring_risk": 0.20,
    "geographical_risk": 0.15,
    "behavioural_risk": 0.15,
    "suspicious_pattern_risk": 0.15,
    "network_risk": 0.20
}

RISK_FACTOR_LABELS = {
    "frequency_risk": "Transaction Frequency Risk",
    "structuring_risk": "Structuring / Smurfing Risk",
    "geographical_risk": "Geographical Risk",
    "behavioural_risk": "Customer Behavioural Risk",
    "suspicious_pattern_risk": "Suspicious Pattern Risk",
    "network_risk": "Transaction Network Risk"
}


# ============================================================
# 4. LOAD CUSTOMER RISK DATA
# ============================================================

def load_customer_data(uploaded_file=None):

    if uploaded_file is not None:

        return pd.read_csv(uploaded_file)

    if DATA_PATH.exists():

        return pd.read_csv(DATA_PATH)

    return None


# ============================================================
# 5. VALIDATE INPUT DATA
# ============================================================

def validate_risk_data(df, customer_column):

    required_columns = [
        customer_column,
        *RISK_WEIGHTS.keys()
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = df[required_columns].copy()

    data[customer_column] = (
        data[customer_column]
        .astype("string")
        .str.strip()
    )

    if data[customer_column].isna().any():

        raise ValueError(
            "Customer identifiers cannot be missing."
        )

    if (data[customer_column] == "").any():

        raise ValueError(
            "Customer identifiers cannot be blank."
        )

    if data[customer_column].duplicated().any():

        raise ValueError(
            "Duplicate customer identifiers found. "
            "Please aggregate the risk indicators to one "
            "record per customer before scoring."
        )

    for column in RISK_WEIGHTS:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        if data[column].isna().any():

            raise ValueError(
                f"Invalid or missing values in {column}. "
                "Provide a numeric score between 0 and 100."
            )

        if not data[column].between(0, 100).all():

            raise ValueError(
                f"{column} must contain scores between 0 and 100."
            )

    return data.reset_index(drop=True)


# ============================================================
# 6. CALCULATE WEIGHTED RISK SCORE
# ============================================================

def calculate_risk_score(df, customer_column):

    result = df.copy()

    total_weight = sum(RISK_WEIGHTS.values())

    if not np.isclose(total_weight, 1.0):

        raise ValueError(
            "Risk factor weights must add up to 1."
        )

    result["risk_score"] = 0.0

    for factor, weight in RISK_WEIGHTS.items():

        result["risk_score"] += (
            result[factor] * weight
        )

    result["risk_score"] = (
        result["risk_score"]
        .clip(0, 100)
        .round(2)
    )

    return result


# ============================================================
# 7. ASSIGN RISK CATEGORY
# ============================================================

def assign_risk_category(score):

    if score < 30:

        return "Low"

    elif score < 60:

        return "Medium"

    else:

        return "High"


def classify_customers(df):

    result = df.copy()

    result["risk_category"] = (
        result["risk_score"]
        .apply(assign_risk_category)
    )

    return result


# ============================================================
# 8. IDENTIFY THE DOMINANT RISK FACTOR
# ============================================================

def identify_dominant_risk_factor(df):

    result = df.copy()

    contribution_columns = []

    for factor, weight in RISK_WEIGHTS.items():

        contribution_column = f"{factor}_contribution"

        result[contribution_column] = (
            result[factor] * weight
        )

        contribution_columns.append(
            contribution_column
        )

    def get_dominant_factor(row):

        highest_column = max(
            contribution_columns,
            key=lambda column: row[column]
        )

        factor = highest_column.replace(
            "_contribution",
            ""
        )

        return RISK_FACTOR_LABELS[factor]

    result["dominant_risk_factor"] = result.apply(
        get_dominant_factor,
        axis=1
    )

    return result


# ============================================================
# 9. GENERATE INVESTIGATION PRIORITY
# ============================================================

def assign_investigation_priority(df):

    result = df.copy()

    priority_mapping = {
        "High": "Priority 1 - Review",
        "Medium": "Priority 2 - Review",
        "Low": "Priority 3 - Routine Monitoring"
    }

    result["investigation_priority"] = (
        result["risk_category"]
        .map(priority_mapping)
    )

    return result


# ============================================================
# 10. GENERATE FINAL RISK REPORT
# ============================================================

def generate_risk_report(df, customer_column):

    result = calculate_risk_score(
        df,
        customer_column
    )

    result = classify_customers(result)

    result = identify_dominant_risk_factor(result)

    result = assign_investigation_priority(result)

    result = result.sort_values(
        by="risk_score",
        ascending=False
    ).reset_index(drop=True)

    result.insert(
        0,
        "risk_rank",
        np.arange(1, len(result) + 1)
    )

    return result


# ============================================================
# 11. CREATE RISK SUMMARY
# ============================================================

def generate_risk_summary(report):

    summary = (
        report["risk_category"]
        .value_counts()
        .reindex(
            ["High", "Medium", "Low"],
            fill_value=0
        )
    )

    return summary


# ============================================================
# 12. EXPORT RISK REPORT
# ============================================================

def export_risk_report(report):

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        report.to_excel(
            writer,
            sheet_name="Customer Risk Scores",
            index=False
        )

        summary = generate_risk_summary(report)

        summary.to_frame(
            name="Customer Count"
        ).to_excel(
            writer,
            sheet_name="Risk Summary"
        )

    output.seek(0)

    return output.getvalue()


# ============================================================
# 13. STREAMLIT DASHBOARD
# ============================================================

def main():

    st.sidebar.header("Risk Scoring Settings")

    uploaded_file = st.sidebar.file_uploader(
        "Upload customer risk indicator CSV",
        type=["csv"]
    )

    data = load_customer_data(
        uploaded_file
    )

    if data is None:

        st.warning(
            "No customer risk dataset found. "
            "Upload a customer risk indicator CSV to proceed."
        )

        st.info(
            "The input dataset must contain a customer identifier "
            "and six risk indicator scores."
        )

        return

    if data.empty:

        st.error(
            "The uploaded dataset is empty."
        )

        return

    st.subheader("Customer Risk Dataset")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.caption(
        f"Total customer records: {len(data):,}"
    )

    # --------------------------------------------------------
    # CUSTOMER IDENTIFIER
    # --------------------------------------------------------

    customer_column = st.sidebar.selectbox(
        "Select Customer Identifier",
        data.columns.tolist()
    )

    # --------------------------------------------------------
    # RISK WEIGHTS
    # --------------------------------------------------------

    st.sidebar.subheader(
        "Risk Factor Weights"
    )

    st.sidebar.caption(
        "The default weights total 100%. "
        "Adjustments are permitted for experimentation."
    )

    custom_weights = {}

    for factor, default_weight in RISK_WEIGHTS.items():

        custom_weights[factor] = (
            st.sidebar.number_input(
                RISK_FACTOR_LABELS[factor],
                min_value=0.0,
                max_value=1.0,
                value=float(default_weight),
                step=0.05,
                format="%.2f"
            )
        )

    weight_total = sum(
        custom_weights.values()
    )

    st.sidebar.write(
        f"Total weight: {weight_total:.0%}"
    )

    if not np.isclose(weight_total, 1.0):

        st.sidebar.warning(
            "Risk weights must total 100%."
        )

    # --------------------------------------------------------
    # RUN RISK SCORING
    # --------------------------------------------------------

    if st.button(
        "Calculate Customer Risk Scores",
        type="primary"
    ):

        try:

            if not np.isclose(weight_total, 1.0):

                raise ValueError(
                    "Please adjust the weights so they total 100%."
                )

            validated_data = validate_risk_data(
                data,
                customer_column
            )

            # Apply the user-selected weights.

            original_weights = RISK_WEIGHTS.copy()

            RISK_WEIGHTS.update(
                custom_weights
            )

            try:

                report = generate_risk_report(
                    validated_data,
                    customer_column
                )

            finally:

                RISK_WEIGHTS.update(
                    original_weights
                )

            st.session_state[
                "customer_risk_report"
            ] = report

            st.success(
                "Customer risk scoring completed successfully."
            )

        except Exception as error:

            st.error(
                f"Risk scoring failed: {error}"
            )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    if "customer_risk_report" not in st.session_state:

        return

    report = st.session_state[
        "customer_risk_report"
    ]

    summary = generate_risk_summary(
        report
    )

    st.divider()

    st.header(
        "Executive Risk Overview"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{len(report):,}"
    )

    col2.metric(
        "High Risk Customers",
        f"{summary['High']:,}"
    )

    col3.metric(
        "Medium Risk Customers",
        f"{summary['Medium']:,}"
    )

    col4.metric(
        "Low Risk Customers",
        f"{summary['Low']:,}"
    )

    # --------------------------------------------------------
    # RISK DISTRIBUTION
    # --------------------------------------------------------

    st.subheader(
        "Customer Risk Distribution"
    )

    chart_data = summary.rename_axis(
        "Risk Category"
    ).reset_index(
        name="Customer Count"
    )

    st.bar_chart(
        chart_data.set_index("Risk Category")
    )

    # --------------------------------------------------------
    # CUSTOMER RISK SCORES
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Customer-Level Risk Assessment"
    )

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # HIGH RISK CUSTOMERS
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "High Risk Customer Identification"
    )

    high_risk = report[
        report["risk_category"] == "High"
    ]

    if high_risk.empty:

        st.success(
            "No customers fall within the configured high-risk band."
        )

    else:

        st.warning(
            f"{len(high_risk)} customer(s) require priority review."
        )

        st.dataframe(
            high_risk,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # DOMINANT RISK FACTORS
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Dominant Risk Factor Analysis"
    )

    factor_distribution = (
        report["dominant_risk_factor"]
        .value_counts()
        .rename_axis("Risk Factor")
        .reset_index(name="Customer Count")
    )

    st.bar_chart(
        factor_distribution.set_index("Risk Factor")
    )

    # --------------------------------------------------------
    # DOWNLOAD REPORT
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Download Risk Assessment Reports"
    )

    excel_report = export_risk_report(
        report
    )

    st.download_button(
        label="Download Complete Risk Assessment (Excel)",
        data=excel_report,
        file_name="aml_customer_risk_assessment.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        )
    )

    st.download_button(
        label="Download Risk Assessment (CSV)",
        data=report.to_csv(index=False),
        file_name="aml_customer_risk_assessment.csv",
        mime="text/csv"
    )

    # --------------------------------------------------------
    # METHODOLOGY
    # --------------------------------------------------------

    with st.expander(
        "Understand the risk scoring methodology"
    ):

        st.markdown(
            """
            **Weighted risk scoring**

            Each customer receives six individual indicator scores
            between 0 and 100.

            The overall risk score is calculated using the weighted
            average of the six indicators.

            **Risk classification**

            - Low: Score below 30
            - Medium: Score from 30 to below 60
            - High: Score of 60 or above

            **Investigation prioritisation**

            Higher-risk customers are placed into a higher
            review-priority category.

            **Important limitations**

            - The risk weights and thresholds are illustrative.
            - Indicator scores must be derived from validated
              detection results or documented analytical rules.
            - A high score does not establish criminal activity.
            - This is a decision-support prototype, not an
              approved bank AML model.
            - Human investigation and compliance review remain
              necessary.
            """
        )


# ============================================================
# 14. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
