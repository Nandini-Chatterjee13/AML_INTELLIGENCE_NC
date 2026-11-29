
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions.csv"
)


# ============================================================
# 2. DATA LOADING
# ============================================================

@st.cache_data
def load_transaction_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("Transaction dataset is empty.")

    return df


# ============================================================
# 3. DATA VALIDATION AND PREPARATION
# ============================================================

def prepare_transactions(
    df,
    account_column,
    date_column,
    amount_column,
    direction_column,
    credit_value,
    debit_value,
    counterparty_column=None
):

    required = [
        account_column,
        date_column,
        amount_column,
        direction_column
    ]

    if counterparty_column:
        required.append(counterparty_column)

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    result = df.copy().reset_index(drop=True)

    result["_row_id"] = np.arange(len(result))

    result["_account"] = (
        result[account_column]
        .astype("string")
        .str.strip()
    )

    result["_date"] = pd.to_datetime(
        result[date_column],
        errors="coerce"
    )

    result["_amount"] = pd.to_numeric(
        result[amount_column],
        errors="coerce"
    )

    result["_direction"] = (
        result[direction_column]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    result["_credit_value"] = str(credit_value).strip().casefold()
    result["_debit_value"] = str(debit_value).strip().casefold()

    result["_is_credit"] = (
        result["_direction"] == result["_credit_value"]
    )

    result["_is_debit"] = (
        result["_direction"] == result["_debit_value"]
    )

    result["_counterparty"] = (
        result[counterparty_column]
        .astype("string")
        .str.strip()
        if counterparty_column
        else pd.Series(
            pd.NA,
            index=result.index,
            dtype="string"
        )
    )

    result = result.dropna(
        subset=["_account", "_date", "_amount"]
    )

    result = result[
        result["_account"].ne("")
        & (result["_amount"] > 0)
    ].copy()

    result = result.sort_values(
        ["_account", "_date", "_row_id"]
    ).reset_index(drop=True)

    return result


# ============================================================
# 4. RAPID MOVEMENT OF FUNDS DETECTION
# ============================================================

def detect_rapid_fund_movement(
    df,
    window_hours=24,
    coverage_percentage=80
):

    """
    Detect debits that are preceded by sufficient incoming
    funds within a configured time window.

    For each debit, calculate the total preceding credits
    within the window.

    A potential alert is raised when the preceding credits
    are sufficient to cover the configured percentage
    of the debit amount.

    This is a screening approximation. It does not establish
    that the same funds were transferred.
    """

    if window_hours <= 0:
        raise ValueError("Window must be positive.")

    if not 0 < coverage_percentage <= 100:
        raise ValueError(
            "Coverage percentage must be between 1 and 100."
        )

    result = df.copy()

    result["preceding_credit_amount"] = 0.0
    result["rapid_movement_flag"] = False

    duration = pd.Timedelta(hours=window_hours)

    for account, group in result.groupby("_account", sort=False):

        group = group.sort_values("_date")

        credits = group[group["_is_credit"]]

        credit_dates = credits["_date"].to_numpy(
            dtype="datetime64[ns]"
        )

        credit_amounts = credits["_amount"].to_numpy(
            dtype=float
        )

        cumulative = np.concatenate(
            ([0.0], np.cumsum(credit_amounts))
        )

        debit_rows = group[group["_is_debit"]]

        for index, row in debit_rows.iterrows():

            start_time = (
                row["_date"] - duration
            ).to_datetime64()

            end_time = row["_date"].to_datetime64()

            start_index = np.searchsorted(
                credit_dates,
                start_time,
                side="left"
            )

            end_index = np.searchsorted(
                credit_dates,
                end_time,
                side="left"
            )

            # Only credits strictly before the debit are considered.
            preceding_credit = (
                cumulative[end_index]
                - cumulative[start_index]
            )

            required_amount = (
                row["_amount"] * coverage_percentage / 100
            )

            result.loc[
                index,
                "preceding_credit_amount"
            ] = preceding_credit

            result.loc[
                index,
                "rapid_movement_flag"
            ] = (
                preceding_credit >= required_amount
                and preceding_credit > 0
            )

    return result


# ============================================================
# 5. REPEATED COUNTERPARTY DETECTION
# ============================================================

def detect_repeated_counterparty(
    df,
    window_hours=24,
    minimum_transfers=3
):

    """
    Identify repeated transactions involving the same
    account and counterparty within a rolling time window.

    The current transaction is included in the count.
    """

    if window_hours <= 0:
        raise ValueError("Window must be positive.")

    if minimum_transfers < 2:
        raise ValueError(
            "Minimum transfers must be at least 2."
        )

    result = df.copy()

    result["counterparty_window_count"] = 0
    result["repeated_counterparty_flag"] = False

    duration = pd.Timedelta(hours=window_hours)

    eligible = result.dropna(
        subset=["_counterparty"]
    )

    for (account, counterparty), group in eligible.groupby(
        ["_account", "_counterparty"],
        sort=False
    ):

        group = group.sort_values("_date")

        dates = group["_date"].to_numpy(
            dtype="datetime64[ns]"
        )

        original_positions = group.index.to_numpy()

        counts = []

        for i, current_date in enumerate(dates):

            start_time = (
                pd.Timestamp(current_date) - duration
            ).to_datetime64()

            start_index = np.searchsorted(
                dates,
                start_time,
                side="left"
            )

            counts.append(
                i - start_index + 1
            )

        counts = np.array(counts)

        result.loc[
            original_positions,
            "counterparty_window_count"
        ] = counts

        result.loc[
            original_positions,
            "repeated_counterparty_flag"
        ] = counts >= minimum_transfers

    return result


# ============================================================
# 6. COMBINE SUSPICIOUS PATTERNS
# ============================================================

def generate_suspicious_pattern_alerts(df):

    result = df.copy()

    result["suspicious_pattern_flag"] = (
        result["rapid_movement_flag"]
        | result["repeated_counterparty_flag"]
    )

    def identify_pattern(row):

        patterns = []

        if row["rapid_movement_flag"]:
            patterns.append("Rapid Movement of Funds")

        if row["repeated_counterparty_flag"]:
            patterns.append("Repeated Counterparty Transfers")

        return (
            "; ".join(patterns)
            if patterns
            else "No Suspicious Pattern Detected"
        )

    result["suspicious_pattern_type"] = result.apply(
        identify_pattern,
        axis=1
    )

    result["pattern_investigation_status"] = np.where(
        result["suspicious_pattern_flag"],
        "Requires Investigation",
        "No Pattern Alert"
    )

    return result


# ============================================================
# 7. CUSTOMER-LEVEL SUMMARY
# ============================================================

def generate_customer_pattern_summary(df):

    summary = (
        df.groupby("_account")
        .agg(
            total_transactions=("_amount", "size"),

            rapid_movement_alerts=(
                "rapid_movement_flag",
                "sum"
            ),

            repeated_counterparty_alerts=(
                "repeated_counterparty_flag",
                "sum"
            ),

            total_suspicious_alerts=(
                "suspicious_pattern_flag",
                "sum"
            ),

            total_transaction_value=(
                "_amount",
                "sum"
            )
        )
        .reset_index()
    )

    summary.rename(
        columns={"_account": "account_id"},
        inplace=True
    )

    summary["account_review_status"] = np.where(
        summary["total_suspicious_alerts"] > 0,
        "Potential Suspicious Activity - Review",
        "No Pattern Alert"
    )

    return summary.sort_values(
        "total_suspicious_alerts",
        ascending=False
    )


# ============================================================
# 8. STREAMLIT DASHBOARD
# ============================================================

def render_dashboard():

    st.title("Suspicious Transaction Pattern Detection")

    st.markdown(
        """
        Identify potentially suspicious transaction sequences
        through rapid movement of funds and repeated
        counterparty transactions.
        """
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    try:
        df = load_transaction_data()

    except Exception as error:
        st.error(str(error))
        return

    st.subheader("Dataset Overview")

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

    # --------------------------------------------------------
    # COLUMN SELECTION
    # --------------------------------------------------------

    st.subheader("Configure Transaction Variables")

    columns = df.columns.tolist()

    def find_candidate(names):

        for name in names:
            for column in columns:
                if column.lower().strip() == name:
                    return column

        return columns[0]

    account_candidates = [
        "account_id",
        "customer_id",
        "account_number"
    ]

    date_candidates = [
        "transaction_date",
        "timestamp",
        "date"
    ]

    amount_candidates = [
        "transaction_amount",
        "amount",
        "txn_amount"
    ]

    direction_candidates = [
        "transaction_type",
        "direction",
        "type"
    ]

    counterparty_candidates = [
        "counterparty_id",
        "beneficiary_id",
        "receiver_id",
        "recipient_id"
    ]

    col1, col2 = st.columns(2)

    with col1:

        account_col = st.selectbox(
            "Account / Customer ID",
            columns,
            index=columns.index(
                find_candidate(account_candidates)
            )
        )

        date_col = st.selectbox(
            "Transaction Date",
            columns,
            index=columns.index(
                find_candidate(date_candidates)
            )
        )

        amount_col = st.selectbox(
            "Transaction Amount",
            columns,
            index=columns.index(
                find_candidate(amount_candidates)
            )
        )

    with col2:

        direction_col = st.selectbox(
            "Transaction Direction",
            columns,
            index=columns.index(
                find_candidate(direction_candidates)
            )
        )

        counterparty_options = [
            "Not Available"
        ] + columns

        counterparty_default = find_candidate(
            counterparty_candidates
        )

        counterparty_col = st.selectbox(
            "Counterparty / Beneficiary ID",
            counterparty_options,
            index=(
                counterparty_options.index(counterparty_default)
                if counterparty_default in counterparty_options
                else 0
            )
        )

    if len({
        account_col,
        date_col,
        amount_col,
        direction_col
    }) != 4:

        st.error(
            "Account, date, amount and direction must "
            "be four different columns."
        )

        return

    counterparty_col = (
        None
        if counterparty_col == "Not Available"
        else counterparty_col
    )

    if counterparty_col in {
        account_col,
        date_col,
        amount_col,
        direction_col
    }:

        st.error(
            "Counterparty column must be different from "
            "the other selected columns."
        )

        return

    # --------------------------------------------------------
    # DIRECTION CONFIGURATION
    # --------------------------------------------------------

    direction_values = (
        df[direction_col]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    if len(direction_values) < 2:

        st.error(
            "The direction column must contain at least "
            "two distinct values representing credits "
            "and debits."
        )

        return

    col1, col2 = st.columns(2)

    with col1:

        credit_value = st.selectbox(
            "Select credit / incoming value",
            direction_values
        )

    with col2:

        debit_options = [
            value for value in direction_values
            if value != credit_value
        ]

        debit_value = st.selectbox(
            "Select debit / outgoing value",
            debit_options
        )

    st.divider()

    # --------------------------------------------------------
    # DETECTION PARAMETERS
    # --------------------------------------------------------

    st.subheader("Detection Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:

        movement_window = st.number_input(
            "Rapid movement window (hours)",
            min_value=1,
            max_value=720,
            value=24
        )

    with col2:

        coverage_percentage = st.slider(
            "Incoming funds coverage (%)",
            min_value=10,
            max_value=100,
            value=80
        )

    with col3:

        minimum_transfers = st.number_input(
            "Minimum counterparty transfers",
            min_value=2,
            max_value=100,
            value=3
        )

    repeated_window = st.number_input(
        "Counterparty monitoring window (hours)",
        min_value=1,
        max_value=720,
        value=24
    )

    if counterparty_col is None:

        st.info(
            "Counterparty analysis will be skipped because "
            "no counterparty identifier is available."
        )

    st.divider()

    # --------------------------------------------------------
    # EXECUTE ANALYSIS
    # --------------------------------------------------------

    if st.button(
        "Run Suspicious Pattern Detection",
        type="primary"
    ):

        try:

            prepared = prepare_transactions(
                df=df,
                account_column=account_col,
                date_column=date_col,
                amount_column=amount_col,
                direction_column=direction_col,
                credit_value=credit_value,
                debit_value=debit_value,
                counterparty_column=counterparty_col
            )

            if prepared.empty:

                st.error(
                    "No valid transactions remain after data "
                    "validation."
                )

                return

            prepared = detect_rapid_fund_movement(
                prepared,
                window_hours=int(movement_window),
                coverage_percentage=coverage_percentage
            )

            if counterparty_col is not None:

                prepared = detect_repeated_counterparty(
                    prepared,
                    window_hours=int(repeated_window),
                    minimum_transfers=int(minimum_transfers)
                )

            else:

                prepared["counterparty_window_count"] = 0

                prepared["repeated_counterparty_flag"] = False

            results = generate_suspicious_pattern_alerts(
                prepared
            )

            summary = generate_customer_pattern_summary(
                results
            )

            st.session_state[
                "pattern_detection_results"
            ] = results

            st.session_state[
                "pattern_detection_summary"
            ] = summary

            st.session_state[
                "pattern_detection_original_columns"
            ] = {
                "account": account_col,
                "date": date_col,
                "amount": amount_col,
                "direction": direction_col,
                "counterparty": counterparty_col
            }

            st.success(
                "Suspicious pattern detection completed."
            )

        except Exception as error:

            st.error(
                f"Detection failed: {error}"
            )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    if "pattern_detection_results" not in st.session_state:
        return

    results = st.session_state[
        "pattern_detection_results"
    ]

    summary = st.session_state[
        "pattern_detection_summary"
    ]

    columns_used = st.session_state[
        "pattern_detection_original_columns"
    ]

    alerts = results[
        results["suspicious_pattern_flag"]
    ].copy()

    total_alerts = len(alerts)

    rapid_alerts = int(
        results["rapid_movement_flag"].sum()
    )

    counterparty_alerts = int(
        results["repeated_counterparty_flag"].sum()
    )

    flagged_accounts = alerts["_account"].nunique()

    st.divider()

    st.subheader("Executive Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Transactions Analysed",
        f"{len(results):,}"
    )

    col2.metric(
        "Suspicious Pattern Alerts",
        f"{total_alerts:,}"
    )

    col3.metric(
        "Rapid Movement Alerts",
        f"{rapid_alerts:,}"
    )

    col4.metric(
        "Accounts Flagged",
        f"{flagged_accounts:,}"
    )

    st.write(
        f"Repeated counterparty alerts: **{counterparty_alerts:,}**"
    )

    # --------------------------------------------------------
    # ALERT TABLE
    # --------------------------------------------------------

    st.subheader("Flagged Transaction Records")

    if alerts.empty:

        st.info(
            "No suspicious transaction patterns were identified "
            "under the selected parameters."
        )

    else:

        display_columns = [
            columns_used["account"],
            columns_used["date"],
            columns_used["amount"],
            columns_used["direction"],
            "preceding_credit_amount",
            "rapid_movement_flag",
            "counterparty_window_count",
            "repeated_counterparty_flag",
            "suspicious_pattern_type",
            "pattern_investigation_status"
        ]

        if columns_used["counterparty"]:

            display_columns.insert(
                4,
                columns_used["counterparty"]
            )

        display_columns = list(dict.fromkeys(
            col for col in display_columns
            if col in alerts.columns
        ))

        st.dataframe(
            alerts[display_columns],
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # CUSTOMER SUMMARY
    # --------------------------------------------------------

    st.divider()

    st.subheader("Account-Level Investigation Summary")

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # VISUALISATION
    # --------------------------------------------------------

    st.divider()

    st.subheader("Suspicious Pattern Distribution")

    distribution = pd.DataFrame({
        "Pattern": [
            "Rapid Movement",
            "Repeated Counterparty"
        ],
        "Alert Count": [
            rapid_alerts,
            counterparty_alerts
        ]
    })

    st.bar_chart(
        distribution.set_index("Pattern")
    )

    # --------------------------------------------------------
    # DOWNLOAD REPORTS
    # --------------------------------------------------------

    st.divider()

    st.subheader("Download Investigation Reports")

    export_columns = [
        columns_used["account"],
        columns_used["date"],
        columns_used["amount"],
        columns_used["direction"],
        "preceding_credit_amount",
        "rapid_movement_flag",
        "counterparty_window_count",
        "repeated_counterparty_flag",
        "suspicious_pattern_flag",
        "suspicious_pattern_type",
        "pattern_investigation_status"
    ]

    if columns_used["counterparty"]:

        export_columns.insert(
            4,
            columns_used["counterparty"]
        )

    export_columns = list(dict.fromkeys(
        col for col in export_columns
        if col in results.columns
    ))

    st.download_button(
        "Download Suspicious Transaction Report",
        data=alerts[export_columns].to_csv(
            index=False
        ).encode("utf-8"),
        file_name="suspicious_transaction_report.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Account-Level Summary",
        data=summary.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="suspicious_account_summary.csv",
        mime="text/csv"
    )

    with st.expander("Detection methodology and limitations"):

        st.markdown(
            """
            **Rapid movement of funds**

            Compares outgoing transactions with the aggregate
            incoming funds received by the same account during
            the preceding configured time window.

            **Repeated counterparty transfers**

            Counts transactions involving the same account
            and counterparty in a rolling time window.

            **Important limitations**

            - Incoming funds are aggregated; the model does not
              establish the provenance of individual funds.
            - It does not trace funds across multiple accounts.
            - The same incoming credit can contribute to the
              screening calculation for multiple subsequent debits.
            - Repeated transfers may represent legitimate
              business activity.
            - Results require investigation and contextual review.
            """
        )


# ============================================================
# 9. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    st.set_page_config(
        page_title="Suspicious Transaction Patterns",
        page_icon="🔎",
        layout="wide"
    )

    render_dashboard()
