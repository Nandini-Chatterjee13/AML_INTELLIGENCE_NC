from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions.csv"
)


# ---------------------------------------------------------
# 2. LOAD TRANSACTION DATA
# ---------------------------------------------------------

def load_transaction_data():
    """Load processed transaction data from the project folder."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Transaction file not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("The transaction dataset is empty.")

    return df


# ---------------------------------------------------------
# 3. STRUCTURING DETECTION LOGIC
# ---------------------------------------------------------

def detect_structuring(
    df,
    customer_column,
    datetime_column,
    amount_column,
    reporting_threshold=1000000,
    proximity_percentage=0.80,
    window_hours=24,
    minimum_transactions=2,
):
    """
    Identify potential structuring patterns.

    A transaction qualifies for screening when:
    1. Its amount is below the reporting threshold.
    2. Its amount is at or above the configured proportion
       of that threshold.

    A potential structuring alert is raised when the
    qualifying transactions for a customer, within the
    rolling time window, meet both:
    - Minimum transaction count.
    - Combined value at least equal to the threshold.

    The rolling window includes the current transaction
    and the preceding window_hours.
    """

    required_columns = [
        customer_column,
        datetime_column,
        amount_column,
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if reporting_threshold <= 0:
        raise ValueError("Reporting threshold must be positive.")

    if not 0 < proximity_percentage < 1:
        raise ValueError(
            "Proximity percentage must be between 0 and 1."
        )

    if window_hours <= 0:
        raise ValueError("Window hours must be positive.")

    if minimum_transactions < 2:
        raise ValueError(
            "Minimum transactions must be at least 2."
        )

    result = df.copy().reset_index(drop=True)

    # Preserve the original row position.
    result["_original_row"] = np.arange(len(result))

    # Standardise date and amount fields.
    result["_transaction_datetime"] = pd.to_datetime(
        result[datetime_column],
        errors="coerce",
    )

    result["_transaction_amount"] = pd.to_numeric(
        result[amount_column],
        errors="coerce",
    )

    # Initialise output columns.
    result["structuring_eligible"] = False
    result["structuring_window_count"] = 0
    result["structuring_window_amount"] = 0.0
    result["structuring_flag"] = False
    result["structuring_rule"] = "No potential structuring pattern"
    result["structuring_status"] = "Normal"

    # Calculate the lower boundary of the screening band.
    lower_amount_limit = (
        reporting_threshold * proximity_percentage
    )

    # A qualifying transaction must be below the threshold
    # but close enough to it to fall within the screening band.
    eligible_mask = (
        result[customer_column].notna()
        & result["_transaction_datetime"].notna()
        & result["_transaction_amount"].notna()
        & (result["_transaction_amount"] >= lower_amount_limit)
        & (result["_transaction_amount"] < reporting_threshold)
        & (result["_transaction_amount"] > 0)
    )

    result.loc[
        eligible_mask, "structuring_eligible"
    ] = True

    eligible_data = result.loc[eligible_mask].copy()

    if eligible_data.empty:
        result.drop(
            columns=[
                "_original_row",
                "_transaction_datetime",
                "_transaction_amount",
            ],
            inplace=True,
        )
        return result

    window_duration = pd.Timedelta(hours=window_hours)

    # Process each customer separately.
    for customer_id, customer_data in eligible_data.groupby(
        customer_column,
        sort=False,
    ):

        customer_data = customer_data.sort_values(
            "_transaction_datetime"
        )

        timestamps = (
            customer_data["_transaction_datetime"]
            .to_numpy(dtype="datetime64[ns]")
        )

        amounts = customer_data[
            "_transaction_amount"
        ].to_numpy(dtype=float)

        original_positions = customer_data[
            "_original_row"
        ].to_numpy(dtype=int)

        # Prefix sums allow efficient rolling amount calculations.
        cumulative_amounts = np.concatenate(
            ([0.0], np.cumsum(amounts))
        )

        window_counts = []
        window_amounts = []

        for i, current_timestamp in enumerate(timestamps):

            window_start = (
                pd.Timestamp(current_timestamp) - window_duration
            ).to_datetime64()

            # Include transactions exactly at the lower boundary.
            start_index = np.searchsorted(
                timestamps,
                window_start,
                side="left",
            )

            # Include transactions at the current timestamp.
            end_index = i + 1

            transaction_count = end_index - start_index

            transaction_amount = (
                cumulative_amounts[end_index]
                - cumulative_amounts[start_index]
            )

            window_counts.append(transaction_count)
            window_amounts.append(transaction_amount)

        window_counts = np.array(window_counts, dtype=int)
        window_amounts = np.array(window_amounts, dtype=float)

        # A potential alert requires both conditions.
        flagged = (
            (window_counts >= minimum_transactions)
            & (window_amounts >= reporting_threshold)
        )

        # Store the rolling calculations against original rows.
        result.loc[
            original_positions,
            "structuring_window_count",
        ] = window_counts

        result.loc[
            original_positions,
            "structuring_window_amount",
        ] = window_amounts

        # The current transaction is the point at which
        # the rolling conditions become satisfied.
        flagged_positions = original_positions[flagged]

        result.loc[
            flagged_positions,
            "structuring_flag",
        ] = True

        result.loc[
            flagged_positions,
            "structuring_rule",
        ] = (
            "Multiple near-threshold transactions "
            "within the configured time window"
        )

        result.loc[
            flagged_positions,
            "structuring_status",
        ] = "Potential Structuring - Review"

    # Remove internal calculation columns.
    result.drop(
        columns=[
            "_original_row",
            "_transaction_datetime",
            "_transaction_amount",
        ],
        inplace=True,
    )

    return result


# ---------------------------------------------------------
# 4. CUSTOMER-LEVEL STRUCTURING SUMMARY
# ---------------------------------------------------------

def generate_structuring_summary(
    df,
    customer_column,
):
    """Generate a customer-level summary of potential alerts."""

    if customer_column not in df.columns:
        raise ValueError(
            f"Customer column '{customer_column}' not found."
        )

    summary = (
        df.groupby(customer_column)
        .agg(
            total_transactions=("structuring_flag", "size"),
            flagged_transactions=("structuring_flag", "sum"),
            maximum_window_count=(
                "structuring_window_count", "max"
            ),
            maximum_window_amount=(
                "structuring_window_amount", "max"
            ),
        )
        .reset_index()
    )

    summary["flagged_percentage"] = (
        summary["flagged_transactions"]
        / summary["total_transactions"]
        * 100
    ).round(2)

    summary["customer_screening_status"] = np.where(
        summary["flagged_transactions"] > 0,
        "Potential Structuring - Review",
        "No Structuring Alert",
    )

    summary = summary.sort_values(
        by="maximum_window_amount",
        ascending=False,
    )

    return summary


# ---------------------------------------------------------
# 5. STREAMLIT DASHBOARD
# ---------------------------------------------------------

def render_structuring_dashboard():

    st.set_page_config(
        page_title="Structuring Detection",
        page_icon="🔍",
        layout="wide",
    )

    st.title("Structuring and Smurfing Detection")

    st.markdown(
        """
        This module screens transaction records for repeated
        near-threshold transactions whose combined value reaches
        a configured reporting threshold within a specified period.

        Alerts are investigative leads, not proof of misconduct.
        """
    )

    try:
        df = load_transaction_data()

    except Exception as error:
        st.error(f"Unable to load transaction data: {error}")
        st.stop()

    st.subheader("Transaction Dataset")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Transactions", f"{len(df):,}")

    with col2:
        st.metric("Available Columns", len(df.columns))

    st.divider()

    st.subheader("Configure Detection Parameters")

    available_columns = df.columns.tolist()

    # Suggest likely columns without assuming a fixed schema.
    customer_candidates = [
        col for col in available_columns
        if any(
            word in col.lower()
            for word in ["customer", "client", "account"]
        )
    ]

    datetime_candidates = [
        col for col in available_columns
        if any(
            word in col.lower()
            for word in ["date", "time", "timestamp"]
        )
    ]

    amount_candidates = [
        col for col in available_columns
        if any(
            word in col.lower()
            for word in ["amount", "value", "transaction"]
        )
        and pd.api.types.is_numeric_dtype(df[col])
    ]

    # Use suggestions when available; otherwise use first column.
    default_customer = (
        customer_candidates[0]
        if customer_candidates
        else available_columns[0]
    )

    default_datetime = (
        datetime_candidates[0]
        if datetime_candidates
        else available_columns[0]
    )

    default_amount = (
        amount_candidates[0]
        if amount_candidates
        else available_columns[0]
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        customer_column = st.selectbox(
            "Customer ID column",
            available_columns,
            index=available_columns.index(default_customer),
        )

    with col2:
        datetime_column = st.selectbox(
            "Transaction date/time column",
            available_columns,
            index=available_columns.index(default_datetime),
        )

    with col3:
        amount_column = st.selectbox(
            "Transaction amount column",
            available_columns,
            index=available_columns.index(default_amount),
        )

    col1, col2 = st.columns(2)

    with col1:
        reporting_threshold = st.number_input(
            "Reporting threshold",
            min_value=1.0,
            value=1000000.0,
            step=100000.0,
            help=(
                "Enter the applicable threshold for the "
                "currency, jurisdiction and transaction type "
                "being analysed."
            ),
        )

        proximity_percentage = st.slider(
            "Near-threshold screening band",
            min_value=0.50,
            max_value=0.99,
            value=0.80,
            step=0.01,
            help=(
                "For 80%, transactions from 80% of the "
                "threshold up to, but not including, the "
                "threshold are screened."
            ),
        )

    with col2:
        window_hours = st.number_input(
            "Rolling time window (hours)",
            min_value=1,
            max_value=720,
            value=24,
            step=1,
        )

        minimum_transactions = st.number_input(
            "Minimum number of transactions",
            min_value=2,
            max_value=100,
            value=2,
            step=1,
        )

    st.caption(
        "The threshold is a configurable screening parameter. "
        "It is not a statement of the legally applicable reporting "
        "requirement in any particular jurisdiction."
    )

    st.divider()

    if st.button(
        "Run Structuring Detection",
        type="primary",
    ):

        if (
            customer_column == datetime_column
            or customer_column == amount_column
            or datetime_column == amount_column
        ):
            st.error(
                "Please select three different columns "
                "for customer ID, date/time and amount."
            )
            st.stop()

        with st.spinner(
            "Analysing customer transaction patterns..."
        ):

            try:
                results = detect_structuring(
                    df=df,
                    customer_column=customer_column,
                    datetime_column=datetime_column,
                    amount_column=amount_column,
                    reporting_threshold=reporting_threshold,
                    proximity_percentage=proximity_percentage,
                    window_hours=int(window_hours),
                    minimum_transactions=int(
                        minimum_transactions
                    ),
                )

                summary = generate_structuring_summary(
                    results,
                    customer_column,
                )

                st.session_state[
                    "structuring_results"
                ] = results

                st.session_state[
                    "structuring_summary"
                ] = summary

                st.session_state[
                    "structuring_customer_column"
                ] = customer_column

                st.success(
                    "Structuring detection completed successfully."
                )

            except Exception as error:
                st.error(
                    f"An error occurred during detection: {error}"
                )

    # Display results only after detection has run.
    if "structuring_results" in st.session_state:

        results = st.session_state[
            "structuring_results"
        ]

        summary = st.session_state[
            "structuring_summary"
        ]

        flagged_results = results[
            results["structuring_flag"]
        ].copy()

        total_transactions = len(results)

        total_alerts = len(flagged_results)

        flagged_customers = (
            flagged_results[
                st.session_state[
                    "structuring_customer_column"
                ]
            ].nunique()
        )

        alert_percentage = (
            total_alerts / total_transactions * 100
            if total_transactions > 0
            else 0
        )

        st.divider()

        st.subheader("Detection Results")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Transactions",
            f"{total_transactions:,}",
        )

        col2.metric(
            "Potential Alerts",
            f"{total_alerts:,}",
        )

        col3.metric(
            "Customers Flagged",
            f"{flagged_customers:,}",
        )

        col4.metric(
            "Alert Percentage",
            f"{alert_percentage:.2f}%",
        )

        st.subheader("Potential Structuring Alerts")

        if flagged_results.empty:
            st.info(
                "No potential structuring patterns were "
                "identified using the selected parameters."
            )

        else:
            st.dataframe(
                flagged_results,
                use_container_width=True,
            )

            st.download_button(
                label="Download Structuring Alerts",
                data=flagged_results.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="structuring_alerts.csv",
                mime="text/csv",
            )

        st.subheader("Customer-Level Summary")

        st.dataframe(
            summary,
            use_container_width=True,
        )

        st.download_button(
            label="Download Customer Summary",
            data=summary.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="structuring_customer_summary.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------
# 6. RUN MODULE INDEPENDENTLY
# ---------------------------------------------------------

if __name__ == "__main__":
    render_structuring_dashboard()
