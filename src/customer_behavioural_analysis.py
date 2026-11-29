from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Behavioural Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Behavioural Analysis")
st.caption(
    "Identify unusual transaction amounts and changes "
    "in customer transaction frequency."
)


# ============================================================
# 2. LOAD TRANSACTION DATA
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions.csv"
)


@st.cache_data
def load_default_data():
    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)


uploaded_file = st.file_uploader(
    "Upload your transaction dataset (CSV)",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        raw_data = pd.read_csv(uploaded_file)
    else:
        raw_data = load_default_data()

except Exception as error:
    st.error(f"Unable to load the dataset: {error}")
    st.stop()


if raw_data is None:
    st.warning(
        "No default dataset was found. Please upload a CSV file."
    )
    st.stop()


if raw_data.empty:
    st.error("The uploaded dataset contains no records.")
    st.stop()


st.success(
    f"Dataset loaded successfully: {len(raw_data):,} transactions."
)


# ============================================================
# 3. SELECT IMPORTANT COLUMNS
# ============================================================

st.subheader("Dataset Configuration")

columns = raw_data.columns.tolist()

if len(columns) < 2:
    st.error("The dataset must contain at least two columns.")
    st.stop()


def find_column(possible_names):
    for name in possible_names:
        for column in columns:
            if column.lower().strip() == name.lower():
                return column
    return None


default_customer = find_column(
    ["customer_id", "client_id", "account_id", "customer"]
)

default_amount = find_column(
    ["transaction_amount", "amount", "txn_amount", "value"]
)

default_date = find_column(
    ["transaction_date", "date", "txn_date", "timestamp"]
)


def default_index(column, fallback=0):
    if column in columns:
        return columns.index(column)
    return fallback


col1, col2, col3 = st.columns(3)

with col1:
    customer_col = st.selectbox(
        "Customer identifier",
        columns,
        index=default_index(default_customer)
    )

with col2:
    amount_col = st.selectbox(
        "Transaction amount",
        columns,
        index=default_index(default_amount, 1)
    )

with col3:
    date_options = ["Not available"] + columns

    date_default = (
        date_options.index(default_date)
        if default_date in columns
        else 0
    )

    date_choice = st.selectbox(
        "Transaction date",
        date_options,
        index=date_default
    )


# ============================================================
# 4. PREPARE THE DATA
# ============================================================

data = raw_data.copy()

data["_customer"] = (
    data[customer_col]
    .astype("string")
    .str.strip()
)

data["_amount"] = pd.to_numeric(
    data[amount_col],
    errors="coerce"
).abs()

if date_choice != "Not available":
    data["_date"] = pd.to_datetime(
        data[date_choice],
        errors="coerce"
    )

    data["_transaction_day"] = data["_date"].dt.normalize()
else:
    data["_date"] = pd.NaT
    data["_transaction_day"] = pd.NaT


data = data.dropna(
    subset=["_customer", "_amount"]
).copy()

data = data[
    data["_customer"].ne("")
].copy()


if data.empty:
    st.error(
        "No valid customer identifiers and transaction amounts "
        "were found. Check your selected columns."
    )
    st.stop()


# ============================================================
# 5. ANALYSE TRANSACTION AMOUNTS
# ============================================================

st.subheader("Transaction Amount Analysis")

col1, col2 = st.columns(2)

with col1:
    z_threshold = st.slider(
        "Standard Z-score threshold",
        min_value=1.0,
        max_value=5.0,
        value=3.0,
        step=0.5
    )

with col2:
    mad_threshold = st.slider(
        "Modified Z-score threshold",
        min_value=1.0,
        max_value=6.0,
        value=3.5,
        step=0.5
    )


# Calculate customer-level historical statistics.
customer_stats = data.groupby("_customer")["_amount"].agg(
    customer_mean="mean",
    customer_std="std",
    customer_median="median",
    transaction_count="count"
)

# Calculate median absolute deviation.
customer_median = data.groupby("_customer")["_amount"].transform(
    "median"
)

data["_absolute_median_deviation"] = (
    data["_amount"] - customer_median
).abs()

customer_mad = data.groupby("_customer")[
    "_absolute_median_deviation"
].transform("median")


# Attach customer statistics to each transaction.
data["_customer_mean"] = data["_customer"].map(
    customer_stats["customer_mean"]
)

data["_customer_std"] = data["_customer"].map(
    customer_stats["customer_std"]
)

data["_customer_median"] = data["_customer"].map(
    customer_stats["customer_median"]
)

data["_customer_history_count"] = data["_customer"].map(
    customer_stats["transaction_count"]
)


# Standard Z-score.
data["amount_z_score"] = np.where(
    data["_customer_std"].fillna(0) > 0,
    (
        data["_amount"] - data["_customer_mean"]
    ) / data["_customer_std"],
    np.nan
)


# Modified Z-score using MAD.
data["amount_modified_z_score"] = np.where(
    customer_mad > 0,
    (
        0.6745
        * (
            data["_amount"]
            - data["_customer_median"]
        )
        / customer_mad
    ),
    np.nan
)


# Require sufficient historical transactions.
data["_sufficient_amount_history"] = (
    data["_customer_history_count"] >= 3
)


# Flag unusually large transactions.
data["unusual_amount_flag"] = (
    data["_sufficient_amount_history"]
    & (
        (data["amount_z_score"] >= z_threshold)
        | (
            data["amount_modified_z_score"]
            >= mad_threshold
        )
    )
)


# ============================================================
# 6. ANALYSE TRANSACTION FREQUENCY
# ============================================================

data["daily_transaction_count"] = np.nan
data["daily_frequency_z_score"] = np.nan
data["unusual_frequency_flag"] = False


if date_choice != "Not available":

    valid_date_data = data.dropna(
        subset=["_transaction_day"]
    ).copy()

    if not valid_date_data.empty:

        # Count transactions per customer per day.
        daily_counts = (
            valid_date_data.groupby(
                ["_customer", "_transaction_day"]
            )
            .size()
            .rename("daily_transaction_count")
            .reset_index()
        )

        # Calculate each customer's usual daily frequency.
        daily_stats = daily_counts.groupby("_customer")[
            "daily_transaction_count"
        ].agg(
            average_daily_count="mean",
            daily_count_std="std",
            observed_days="count"
        )

        daily_counts["average_daily_count"] = (
            daily_counts["_customer"].map(
                daily_stats["average_daily_count"]
            )
        )

        daily_counts["daily_count_std"] = (
            daily_counts["_customer"].map(
                daily_stats["daily_count_std"]
            )
        )

        daily_counts["observed_days"] = (
            daily_counts["_customer"].map(
                daily_stats["observed_days"]
            )
        )

        daily_counts["daily_frequency_z_score"] = np.where(
            (
                daily_counts["daily_count_std"].fillna(0) > 0
            )
            & (
                daily_counts["observed_days"] >= 3
            ),
            (
                daily_counts["daily_transaction_count"]
                - daily_counts["average_daily_count"]
            ) / daily_counts["daily_count_std"],
            np.nan
        )

        daily_counts["unusual_frequency_flag"] = (
            (
                daily_counts["daily_frequency_z_score"]
                >= z_threshold
            )
            & (
                daily_counts["observed_days"] >= 3
            )
        )

        # Merge daily frequency information into transactions.
        data = data.merge(
            daily_counts[
                [
                    "_customer",
                    "_transaction_day",
                    "daily_transaction_count",
                    "daily_frequency_z_score",
                    "unusual_frequency_flag"
                ]
            ],
            on=["_customer", "_transaction_day"],
            how="left",
            suffixes=("", "_daily")
        )

        data["unusual_frequency_flag"] = (
            data["unusual_frequency_flag"]
            .fillna(False)
            .astype(bool)
        )


# ============================================================
# 7. GENERATE BEHAVIOURAL ALERTS
# ============================================================

data["behavioural_alert"] = (
    data["unusual_amount_flag"]
    | data["unusual_frequency_flag"]
)

data["alert_reason"] = ""

data.loc[
    data["unusual_amount_flag"],
    "alert_reason"
] = "Unusual transaction amount"

data.loc[
    data["unusual_frequency_flag"],
    "alert_reason"
] = "Unusual transaction frequency"

data.loc[
    data["unusual_amount_flag"]
    & data["unusual_frequency_flag"],
    "alert_reason"
] = "Unusual amount and frequency"


data["investigation_status"] = np.where(
    data["behavioural_alert"],
    "Requires Review",
    "No Behavioural Alert"
)


# ============================================================
# 8. CUSTOMER-LEVEL SUMMARY
# ============================================================

customer_summary = data.groupby("_customer").agg(
    total_transactions=("_amount", "count"),
    average_transaction_amount=("_amount", "mean"),
    median_transaction_amount=("_amount", "median"),
    maximum_transaction_amount=("_amount", "max"),
    unusual_amount_alerts=("unusual_amount_flag", "sum"),
    unusual_frequency_alerts=("unusual_frequency_flag", "sum"),
    total_behavioural_alerts=("behavioural_alert", "sum")
).reset_index()

customer_summary = customer_summary.rename(
    columns={"_customer": "customer_id"}
)

customer_summary["average_transaction_amount"] = (
    customer_summary["average_transaction_amount"].round(2)
)

customer_summary["median_transaction_amount"] = (
    customer_summary["median_transaction_amount"].round(2)
)

customer_summary["maximum_transaction_amount"] = (
    customer_summary["maximum_transaction_amount"].round(2)
)


# ============================================================
# 9. EXECUTIVE OVERVIEW
# ============================================================

st.divider()
st.subheader("Executive Overview")

total_customers = data["_customer"].nunique()
total_transactions = len(data)

total_amount_alerts = int(
    data["unusual_amount_flag"].sum()
)

total_frequency_alerts = int(
    data["unusual_frequency_flag"].sum()
)

total_behavioural_alerts = int(
    data["behavioural_alert"].sum()
)

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

metric2.metric(
    "Transactions Analysed",
    f"{total_transactions:,}"
)

metric3.metric(
    "Unusual Amount Alerts",
    f"{total_amount_alerts:,}"
)

metric4.metric(
    "Behavioural Alerts",
    f"{total_behavioural_alerts:,}"
)


st.write(
    f"Unusual frequency alerts identified: "
    f"**{total_frequency_alerts:,}**"
)


# ============================================================
# 10. CUSTOMER ALERT SUMMARY
# ============================================================

st.divider()
st.subheader("Customer Behavioural Summary")

st.dataframe(
    customer_summary.sort_values(
        "total_behavioural_alerts",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 11. ALERT FILTERING
# ============================================================

st.divider()
st.subheader("Behavioural Alert Investigation")

alert_filter = data[data["behavioural_alert"]].copy()

if alert_filter.empty:
    st.info(
        "No behavioural alerts were identified using the "
        "current thresholds."
    )
else:

    selected_reason = st.selectbox(
        "Filter by alert type",
        [
            "All Alerts",
            "Unusual transaction amount",
            "Unusual transaction frequency",
            "Unusual amount and frequency"
        ]
    )

    if selected_reason != "All Alerts":
        alert_filter = alert_filter[
            alert_filter["alert_reason"] == selected_reason
        ]

    display_columns = [
        customer_col,
        amount_col,
        "amount_z_score",
        "amount_modified_z_score",
        "unusual_amount_flag",
        "daily_transaction_count",
        "daily_frequency_z_score",
        "unusual_frequency_flag",
        "alert_reason",
        "investigation_status"
    ]

    if date_choice != "Not available":
        display_columns.insert(2, date_choice)

    # Remove duplicate column names while preserving order.
    display_columns = list(dict.fromkeys(display_columns))

    display_columns = [
        column for column in display_columns
        if column in alert_filter.columns
    ]

    st.dataframe(
        alert_filter[display_columns].round(3),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 12. VISUAL ANALYSIS
# ============================================================

st.divider()
st.subheader("Behavioural Insights")

chart1, chart2 = st.columns(2)

with chart1:
    st.write("Customers with the Most Behavioural Alerts")

    top_customers = (
        customer_summary.sort_values(
            "total_behavioural_alerts",
            ascending=False
        )
        .head(10)
        .set_index("customer_id")
    )

    st.bar_chart(
        top_customers["total_behavioural_alerts"]
    )


with chart2:
    st.write("Alert Type Distribution")

    alert_distribution = pd.DataFrame(
        {
            "Alert Type": [
                "Unusual Amount",
                "Unusual Frequency"
            ],
            "Count": [
                total_amount_alerts,
                total_frequency_alerts
            ]
        }
    )

    st.bar_chart(
        alert_distribution.set_index("Alert Type")
    )


# ============================================================
# 13. EXPORT RESULTS
# ============================================================

st.divider()
st.subheader("Download Analysis Results")

export_columns = [
    customer_col,
    amount_col,
    "amount_z_score",
    "amount_modified_z_score",
    "unusual_amount_flag",
    "daily_transaction_count",
    "daily_frequency_z_score",
    "unusual_frequency_flag",
    "behavioural_alert",
    "alert_reason",
    "investigation_status"
]

if date_choice != "Not available":
    export_columns.insert(2, date_choice)

export_columns = list(dict.fromkeys(export_columns))

export_columns = [
    column for column in export_columns
    if column in data.columns
]

transaction_export = data[export_columns].copy()

st.download_button(
    label="Download Transaction-Level Analysis",
    data=transaction_export.to_csv(index=False).encode("utf-8"),
    file_name="customer_behavioural_analysis.csv",
    mime="text/csv"
)

st.download_button(
    label="Download Customer Summary",
    data=customer_summary.to_csv(index=False).encode("utf-8"),
    file_name="customer_behavioural_summary.csv",
    mime="text/csv"
)


# ============================================================
# 14. METHODOLOGY AND LIMITATIONS
# ============================================================

with st.expander("Understand the analytical methodology"):

    st.markdown(
        """
        **Standard Z-score**

        Measures how many standard deviations a transaction
        amount is above or below the customer's average.

        **Modified Z-score**

        Uses the median and Median Absolute Deviation (MAD).
        It is less sensitive to extreme values.

        **Transaction Frequency**

        Compares a customer's daily transaction count with
        their average and standard deviation of daily counts.

        **Important limitations**

        - The calculations use the available dataset as the
          customer's reference history.
        - At least three transactions are required for the
          amount-based screening.
        - At least three observed transaction days are required
          for frequency-based screening.
        - A zero standard deviation or zero MAD can prevent
          meaningful statistical scoring.
        - Alerts are indicators for investigation, not proof
          of suspicious activity.
        - Production AML systems should use appropriate
          historical windows, data-quality checks, and
          institution-approved thresholds.
        """
    )

st.caption(
    "AML Intelligence | Customer Behavioural Analysis Module"
)
