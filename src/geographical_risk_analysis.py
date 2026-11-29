import pandas as pd
import numpy as np
import streamlit as st

from pathlib import Path


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions.csv"
)


# ==========================================================
# 2. LOAD TRANSACTION DATA
# ==========================================================

def load_transaction_data():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Transaction dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:

        raise ValueError(
            "Transaction dataset is empty."
        )

    return df


# ==========================================================
# 3. COUNTRY RISK MAPPING
# ==========================================================

def prepare_country_risk_mapping(
    country_risk_df,
    country_column="country",
    score_column="risk_score"
):
    """
    Validate and standardise the jurisdiction risk mapping.

    Expected structure:
        country       risk_score
        Country A     25
        Country B     55
        Country C     85

    Risk scores must be supplied by the user using an
    approved organisational methodology.
    """

    required_columns = [
        country_column,
        score_column
    ]

    missing = [
        col for col in required_columns
        if col not in country_risk_df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing mapping columns: {missing}"
        )

    mapping = country_risk_df[
        required_columns
    ].copy()

    mapping.columns = [
        "country",
        "risk_score"
    ]

    mapping["country"] = (
        mapping["country"]
        .astype("string")
        .str.strip()
    )

    mapping["risk_score"] = pd.to_numeric(
        mapping["risk_score"],
        errors="coerce"
    )

    mapping = mapping.dropna(
        subset=["country", "risk_score"]
    )

    mapping = mapping[
        mapping["country"] != ""
    ]

    if mapping.empty:

        raise ValueError(
            "No valid country-risk mappings were provided."
        )

    if (
        (mapping["risk_score"] < 0)
        | (mapping["risk_score"] > 100)
    ).any():

        raise ValueError(
            "Risk scores must be between 0 and 100."
        )

    mapping["country_key"] = (
        mapping["country"]
        .str.casefold()
    )

    if mapping["country_key"].duplicated().any():

        raise ValueError(
            "Duplicate country names found in risk mapping."
        )

    return mapping


# ==========================================================
# 4. GEOGRAPHICAL RISK CLASSIFICATION
# ==========================================================

def classify_geographical_risk(
    score,
    medium_threshold=40,
    high_threshold=70
):

    """
    Categorise geographical risk.

    Low: score below medium threshold.
    Medium: score from medium threshold to below high threshold.
    High: score equal to or above high threshold.
    """

    if pd.isna(score):
        return "Unclassified"

    if score >= high_threshold:
        return "High"

    elif score >= medium_threshold:
        return "Medium"

    else:
        return "Low"


# ==========================================================
# 5. TRANSACTION-LEVEL GEOGRAPHICAL RISK ANALYSIS
# ==========================================================

def analyse_geographical_risk(
    df,
    transaction_country_column,
    country_risk_df,
    medium_threshold=40,
    high_threshold=70
):

    """
    Assign geographical risk scores to transactions.

    Transactions with no matching jurisdiction score
    remain Unclassified.
    """

    if transaction_country_column not in df.columns:

        raise ValueError(
            f"Column '{transaction_country_column}' not found."
        )

    if not 0 <= medium_threshold < high_threshold <= 100:

        raise ValueError(
            "Thresholds must satisfy "
            "0 <= medium < high <= 100."
        )

    mapping = prepare_country_risk_mapping(
        country_risk_df
    )

    result = df.copy()

    result["country_key"] = (
        result[transaction_country_column]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    result = result.merge(
        mapping[
            ["country_key", "risk_score"]
        ],
        on="country_key",
        how="left",
        validate="many_to_one"
    )

    result.rename(
        columns={
            "risk_score": "geographical_risk_score"
        },
        inplace=True
    )

    result["geographical_risk_category"] = (
        result["geographical_risk_score"].apply(
            lambda score: classify_geographical_risk(
                score,
                medium_threshold,
                high_threshold
            )
        )
    )

    result["geographical_risk_flag"] = (
        result["geographical_risk_category"] == "High"
    )

    result["geographical_review_status"] = np.where(
        result["geographical_risk_flag"],
        "High Geographic Risk - Review",
        np.where(
            result["geographical_risk_category"] == "Unclassified",
            "Risk Mapping Required",
            "No High Geographic Risk Flag"
        )
    )

    result.drop(
        columns=["country_key"],
        inplace=True
    )

    return result


# ==========================================================
# 6. CUSTOMER-LEVEL RISK SUMMARY
# ==========================================================

def generate_customer_geographical_summary(
    df,
    customer_column
):

    """
    Generate geographical exposure statistics
    for each customer.
    """

    required_columns = [
        customer_column,
        "geographical_risk_score",
        "geographical_risk_flag"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Required column '{column}' not found."
            )

    valid = df.dropna(
        subset=[customer_column]
    )

    summary = (
        valid.groupby(customer_column)
        .agg(
            total_transactions=(
                customer_column,
                "size"
            ),

            high_risk_transactions=(
                "geographical_risk_flag",
                "sum"
            ),

            average_geographical_risk=(
                "geographical_risk_score",
                "mean"
            ),

            maximum_geographical_risk=(
                "geographical_risk_score",
                "max"
            )
        )
        .reset_index()
    )

    summary["high_risk_transaction_percentage"] = (
        summary["high_risk_transactions"]
        / summary["total_transactions"]
        * 100
    ).round(2)

    summary["average_geographical_risk"] = (
        summary["average_geographical_risk"]
        .round(2)
    )

    summary["customer_geographical_status"] = np.where(
        summary["high_risk_transactions"] > 0,
        "High Geographic Exposure - Review",
        "No High Geographic Risk Flag"
    )

    return summary.sort_values(
        "high_risk_transactions",
        ascending=False
    )


# ==========================================================
# 7. COUNTRY-LEVEL EXPOSURE SUMMARY
# ==========================================================

def generate_country_exposure_summary(
    df,
    transaction_country_column
):

    summary = (
        df.groupby(
            [
                transaction_country_column,
                "geographical_risk_category"
            ],
            dropna=False
        )
        .agg(
            total_transactions=(
                "geographical_risk_category",
                "size"
            ),

            average_risk_score=(
                "geographical_risk_score",
                "mean"
            ),

            high_risk_transactions=(
                "geographical_risk_flag",
                "sum"
            )
        )
        .reset_index()
    )

    summary["average_risk_score"] = (
        summary["average_risk_score"].round(2)
    )

    return summary.sort_values(
        "total_transactions",
        ascending=False
    )


# ==========================================================
# 8. STREAMLIT DASHBOARD
# ==========================================================

def render_geographical_risk_dashboard():

    st.title(
        "Geographical Risk Analysis"
    )

    st.write(
        """
        Analyse transaction exposure across jurisdictions
        and identify transactions involving countries
        classified as higher risk under your configured
        institutional risk methodology.
        """
    )

    st.divider()

    # ------------------------------------------------------
    # LOAD TRANSACTION DATA
    # ------------------------------------------------------

    try:

        df = load_transaction_data()

    except Exception as error:

        st.error(
            f"Unable to load transaction data: {error}"
        )

        return

    st.subheader(
        "Transaction Dataset Overview"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Transactions",
        f"{len(df):,}"
    )

    col2.metric(
        "Available Variables",
        len(df.columns)
    )

    st.divider()

    # ------------------------------------------------------
    # SELECT TRANSACTION COUNTRY COLUMN
    # ------------------------------------------------------

    st.subheader(
        "Transaction Configuration"
    )

    transaction_country_column = st.selectbox(
        "Select transaction country column",
        options=df.columns.tolist()
    )

    # ------------------------------------------------------
    # COUNTRY RISK MAPPING
    # ------------------------------------------------------

    st.subheader(
        "Configure Jurisdiction Risk Scores"
    )

    st.info(
        """
        Upload a CSV containing country and risk_score
        columns. Risk scores must be based on your
        organisation's approved and current methodology.
        """
    )

    st.download_button(
        "Download Risk Mapping Template",
        data=pd.DataFrame(
            columns=["country", "risk_score"]
        ).to_csv(index=False),
        file_name="country_risk_mapping_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload country risk mapping CSV",
        type=["csv"]
    )

    if uploaded_file is None:

        st.warning(
            "Please upload your approved country-risk "
            "mapping to proceed."
        )

        return

    try:

        country_risk_df = pd.read_csv(
            uploaded_file
        )

        country_risk_df = prepare_country_risk_mapping(
            country_risk_df
        )

        st.success(
            "Country risk mapping loaded successfully."
        )

        st.dataframe(
            country_risk_df[
                ["country", "risk_score"]
            ],
            use_container_width=True,
            hide_index=True
        )

    except Exception as error:

        st.error(
            f"Invalid country-risk mapping: {error}"
        )

        return

    st.divider()

    # ------------------------------------------------------
    # RISK CLASSIFICATION THRESHOLDS
    # ------------------------------------------------------

    st.subheader(
        "Risk Classification Parameters"
    )

    col1, col2 = st.columns(2)

    with col1:

        medium_threshold = st.number_input(
            "Medium risk threshold",
            min_value=0,
            max_value=99,
            value=40
        )

    with col2:

        high_threshold = st.number_input(
            "High risk threshold",
            min_value=1,
            max_value=100,
            value=70
        )

    if medium_threshold >= high_threshold:

        st.error(
            "High-risk threshold must exceed "
            "medium-risk threshold."
        )

        return

    # ------------------------------------------------------
    # RUN GEOGRAPHICAL ANALYSIS
    # ------------------------------------------------------

    if st.button(
        "Run Geographical Risk Analysis",
        type="primary"
    ):

        try:

            results = analyse_geographical_risk(
                df=df,
                transaction_country_column=(
                    transaction_country_column
                ),
                country_risk_df=country_risk_df,
                medium_threshold=medium_threshold,
                high_threshold=high_threshold
            )

            customer_summary = (
                generate_customer_geographical_summary(
                    results,
                    "customer_id"
                )
                if "customer_id" in results.columns
                else None
            )

            country_summary = (
                generate_country_exposure_summary(
                    results,
                    transaction_country_column
                )
            )

            st.session_state[
                "geographical_results"
            ] = results

            st.session_state[
                "geographical_customer_summary"
            ] = customer_summary

            st.session_state[
                "geographical_country_summary"
            ] = country_summary

            st.success(
                "Geographical risk analysis completed."
            )

        except Exception as error:

            st.error(
                f"Analysis failed: {error}"
            )

            return

    # ------------------------------------------------------
    # DISPLAY ANALYSIS RESULTS
    # ------------------------------------------------------

    if "geographical_results" in st.session_state:

        results = st.session_state[
            "geographical_results"
        ]

        customer_summary = st.session_state[
            "geographical_customer_summary"
        ]

        country_summary = st.session_state[
            "geographical_country_summary"
        ]

        high_risk = results[
            results["geographical_risk_category"] == "High"
        ]

        medium_risk = results[
            results["geographical_risk_category"] == "Medium"
        ]

        low_risk = results[
            results["geographical_risk_category"] == "Low"
        ]

        unclassified = results[
            results["geographical_risk_category"] == "Unclassified"
        ]

        st.divider()

        st.subheader(
            "Geographical Risk Overview"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "High Risk",
            f"{len(high_risk):,}"
        )

        col2.metric(
            "Medium Risk",
            f"{len(medium_risk):,}"
        )

        col3.metric(
            "Low Risk",
            f"{len(low_risk):,}"
        )

        col4.metric(
            "Unclassified",
            f"{len(unclassified):,}"
        )

        # --------------------------------------------------
        # RISK DISTRIBUTION CHART
        # --------------------------------------------------

        st.subheader(
            "Transaction Risk Distribution"
        )

        risk_distribution = (
            results[
                "geographical_risk_category"
            ]
            .value_counts()
            .rename_axis("Risk Category")
            .reset_index(name="Transactions")
        )

        st.bar_chart(
            risk_distribution,
            x="Risk Category",
            y="Transactions"
        )

        # --------------------------------------------------
        # FLAGGED TRANSACTIONS
        # --------------------------------------------------

        st.divider()

        st.subheader(
            "High-Risk Geographic Transactions"
        )

        if high_risk.empty:

            st.success(
                "No transactions were classified as "
                "high geographical risk."
            )

        else:

            st.dataframe(
                high_risk,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download High-Risk Transactions",
                data=high_risk.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="high_geographical_risk_transactions.csv",
                mime="text/csv"
            )

        # --------------------------------------------------
        # COUNTRY EXPOSURE
        # --------------------------------------------------

        st.divider()

        st.subheader(
            "Country-Level Exposure Analysis"
        )

        st.dataframe(
            country_summary,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Country Exposure Report",
            data=country_summary.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="country_exposure_summary.csv",
            mime="text/csv"
        )

        # --------------------------------------------------
        # CUSTOMER EXPOSURE
        # --------------------------------------------------

        st.divider()

        st.subheader(
            "Customer-Level Geographic Exposure"
        )

        if customer_summary is not None:

            st.dataframe(
                customer_summary,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Customer Risk Report",
                data=customer_summary.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="customer_geographical_risk_report.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "No customer_id column was detected. "
                "Customer-level reporting is unavailable."
            )


# ==========================================================
# 9. EXECUTE MODULE
# ==========================================================

if __name__ == "__main__":

    st.set_page_config(
        page_title="AML Geographical Risk Analysis",
        page_icon="🌍",
        layout="wide"
    )

    render_geographical_risk_dashboard()
