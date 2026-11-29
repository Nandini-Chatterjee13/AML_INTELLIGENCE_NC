import pandas as pd
import numpy as np
import streamlit as st

from pathlib import Path


# ==========================================================
# 1. LOAD TRANSACTION DATA
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions.csv"
)


def load_transaction_data():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Transaction dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:

        raise ValueError(
            "The transaction dataset is empty."
        )

    return df


# ==========================================================
# 2. TRANSACTION FREQUENCY DETECTION ENGINE
# ==========================================================

def detect_unusual_frequency(
    df,
    customer_column,
    datetime_column,
    window_hours=24,
    minimum_transactions=5
):

    """
    Identifies customers conducting an unusually high
    number of transactions within a rolling time window.

    Parameters
    ----------
    df : pandas DataFrame
        Transaction dataset.

    customer_column : str
        Customer identifier column.

    datetime_column : str
        Transaction date/time column.

    window_hours : int
        Rolling monitoring window in hours.

    minimum_transactions : int
        Minimum number of transactions required
        to trigger an alert.

    Returns
    -------
    pandas DataFrame
        Transaction dataset with frequency indicators.
    """

    # ------------------------------------------------------
    # Validate inputs
    # ------------------------------------------------------

    if customer_column not in df.columns:

        raise ValueError(
            f"Customer column '{customer_column}' not found."
        )

    if datetime_column not in df.columns:

        raise ValueError(
            f"Datetime column '{datetime_column}' not found."
        )

    if window_hours < 1:

        raise ValueError(
            "Monitoring window must be at least 1 hour."
        )

    if minimum_transactions < 2:

        raise ValueError(
            "Minimum transactions must be at least 2."
        )

    if df.empty:

        raise ValueError(
            "Cannot analyse an empty transaction dataset."
        )

    # ------------------------------------------------------
    # Prepare dataset
    # ------------------------------------------------------

    result = df.copy().reset_index(drop=True)

    result["_original_row"] = np.arange(len(result))

    result["_parsed_datetime"] = pd.to_datetime(
        result[datetime_column],
        errors="coerce"
    )

    # Initialise output columns

    result["frequency_window_count"] = 0

    result["frequency_flag"] = False

    result["frequency_rule"] = (
        f"{minimum_transactions} or more transactions "
        f"within {window_hours} hours"
    )

    # ------------------------------------------------------
    # Remove invalid customer IDs and timestamps
    # for the purpose of frequency calculations
    # ------------------------------------------------------

    valid = result.dropna(
        subset=[
            customer_column,
            "_parsed_datetime"
        ]
    ).copy()

    if valid.empty:

        result = result.drop(
            columns=[
                "_original_row",
                "_parsed_datetime"
            ]
        )

        return result

    # ------------------------------------------------------
    # Sort transactions by customer and timestamp
    # ------------------------------------------------------

    valid = valid.sort_values(
        [customer_column, "_parsed_datetime"],
        kind="stable"
    )

    # ------------------------------------------------------
    # Rolling frequency calculation
    # ------------------------------------------------------

    for customer_id, group in valid.groupby(
        customer_column,
        sort=False
    ):

        timestamps = (
            group["_parsed_datetime"]
            .to_numpy(dtype="datetime64[ns]")
        )

        # Calculate the beginning of each rolling window

        window_start = (
            timestamps
            - np.timedelta64(window_hours, "h")
        )

        # Find the first transaction inside each window

        left_positions = np.searchsorted(
            timestamps,
            window_start,
            side="left"
        )

        # Number of transactions in each rolling window,
        # including the current transaction

        transaction_counts = (
            np.arange(len(timestamps))
            - left_positions
            + 1
        )

        # Map results back to original rows

        original_positions = (
            group["_original_row"].to_numpy()
        )

        result.loc[
            original_positions,
            "frequency_window_count"
        ] = transaction_counts

    # ------------------------------------------------------
    # Generate monitoring alerts
    # ------------------------------------------------------

    result["frequency_flag"] = (
        result["frequency_window_count"]
        >= minimum_transactions
    )

    # ------------------------------------------------------
    # Create alert classification
    # ------------------------------------------------------

    result["frequency_status"] = np.where(
        result["frequency_flag"],
        "High Frequency - Review",
        "Normal"
    )

    # ------------------------------------------------------
    # Remove temporary columns
    # ------------------------------------------------------

    result = result.drop(
        columns=[
            "_original_row",
            "_parsed_datetime"
        ]
    )

    return result


# ==========================================================
# 3. CUSTOMER-LEVEL FREQUENCY SUMMARY
# ==========================================================

def generate_customer_frequency_summary(
    df,
    customer_column
):

    """
    Generates a customer-level summary of transaction
    frequency alerts.
    """

    summary = (
        df.groupby(customer_column)
        .agg(
            total_transactions=(
                customer_column,
                "size"
            ),

            flagged_transactions=(
                "frequency_flag",
                "sum"
            ),

            maximum_window_frequency=(
                "frequency_window_count",
                "max"
            )
        )
        .reset_index()
    )

    summary["frequency_alert_percentage"] = (
        summary["flagged_transactions"]
        / summary["total_transactions"]
        * 100
    ).round(2)

    summary = summary.sort_values(
        "flagged_transactions",
        ascending=False
    )

    return summary


# ==========================================================
# 4. STREAMLIT DASHBOARD
# ==========================================================

def render_frequency_dashboard():

    st.title(
        "Unusual Transaction Frequency Detection"
    )

    st.markdown(
        """
        Identify customers conducting unusually frequent
        transactions within a predefined monitoring window.
        """
    )

    st.divider()

    # ------------------------------------------------------
    # Load dataset
    # ------------------------------------------------------

    try:

        df = load_transaction_data()

    except Exception as error:

        st.error(str(error))

        return

    # ------------------------------------------------------
    # Dataset overview
    # ------------------------------------------------------

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Transactions",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Customers",
        f"{df.select_dtypes(include='object').nunique().max():,}"
        if not df.select_dtypes(include="object").empty
        else "N/A"
    )

    st.divider()

    # ------------------------------------------------------
    # Column selection
    # ------------------------------------------------------

    st.subheader(
        "Configure Monitoring Parameters"
    )

    customer_column = st.selectbox(
        "Select Customer ID Column",
        options=df.columns.tolist()
    )

    datetime_column = st.selectbox(
        "Select Transaction Date/Time Column",
        options=df.columns.tolist()
    )

    # ------------------------------------------------------
    # Monitoring parameters
    # ------------------------------------------------------

    col1, col2 = st.columns(2)

    window_hours = col1.number_input(
        "Monitoring Window (Hours)",
        min_value=1,
        max_value=720,
        value=24
    )

    minimum_transactions = col2.number_input(
        "Minimum Transactions",
        min_value=2,
        max_value=100,
        value=5
    )

    # ------------------------------------------------------
    # Execute monitoring
    # ------------------------------------------------------

    if st.button(
        "Run Frequency Detection",
        type="primary"
    ):

        try:

            monitored_df = detect_unusual_frequency(
                df=df,
                customer_column=customer_column,
                datetime_column=datetime_column,
                window_hours=int(window_hours),
                minimum_transactions=int(
                    minimum_transactions
                )
            )

            st.session_state["frequency_results"] = (
                monitored_df
            )

            st.session_state["frequency_customer_column"] = (
                customer_column
            )

        except Exception as error:

            st.error(
                f"Frequency detection failed: {error}"
            )

            return

    # ------------------------------------------------------
    # Display results
    # ------------------------------------------------------

    if "frequency_results" in st.session_state:

        monitored_df = st.session_state[
            "frequency_results"
        ]

        selected_customer = st.session_state[
            "frequency_customer_column"
        ]

        flagged_df = monitored_df[
            monitored_df["frequency_flag"]
        ]

        total_valid = (
            monitored_df["frequency_window_count"] > 0
        ).sum()

        total_flagged = len(flagged_df)

        alert_percentage = (
            total_flagged / total_valid * 100
            if total_valid > 0
            else 0
        )

        st.divider()

        st.subheader(
            "Frequency Monitoring Results"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Flagged Transactions",
            f"{total_flagged:,}"
        )

        col2.metric(
            "Flagged Percentage",
            f"{alert_percentage:.2f}%"
        )

        col3.metric(
            "Customers Flagged",
            f"{flagged_df[selected_customer].nunique():,}"
        )

        # --------------------------------------------------
        # Flagged transaction records
        # --------------------------------------------------

        st.subheader(
            "Transactions Requiring Review"
        )

        if not flagged_df.empty:

            st.dataframe(
                flagged_df,
                use_container_width=True,
                hide_index=True
            )

            csv_data = flagged_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Frequency Alerts",
                data=csv_data,
                file_name="frequency_monitoring_alerts.csv",
                mime="text/csv"
            )

        else:

            st.success(
                "No transactions met the configured "
                "frequency threshold."
            )

        # --------------------------------------------------
        # Customer-level summary
        # --------------------------------------------------

        st.divider()

        st.subheader(
            "Customer-Level Frequency Analysis"
        )

        customer_summary = (
            generate_customer_frequency_summary(
                monitored_df,
                selected_customer
            )
        )

        st.dataframe(
            customer_summary,
            use_container_width=True,
            hide_index=True
        )

        summary_csv = customer_summary.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Customer Summary",
            data=summary_csv,
            file_name="customer_frequency_summary.csv",
            mime="text/csv"
        )


# ==========================================================
# 5. MODULE EXECUTION
# ==========================================================

if __name__ == "__main__":

    render_frequency_dashboard()
