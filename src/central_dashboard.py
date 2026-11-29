
from pathlib import Path
import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

st.set_page_config(
    page_title="AML Intelligence | Command Centre",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# 2. REPORT FILE CONFIGURATION
# ============================================================

REPORT_CONFIG = {
    "transactions": {
        "label": "Processed Transactions",
        "candidates": [
            "processed_transactions.csv"
        ],
        "keywords": ["processed", "transaction"]
    },
    "alerts": {
        "label": "AML Monitoring Alerts",
        "candidates": [
            "aml_monitoring_alerts.csv",
            "suspicious_transaction_report.csv",
            "anomaly_detection_results.csv"
        ],
        "keywords": ["alert", "monitoring"]
    },
    "risk": {
        "label": "Customer Risk Scores",
        "candidates": [
            "customer_risk_scores.csv",
            "customer_risk_indicators.csv",
            "risk_scoring_results.csv"
        ],
        "keywords": ["risk", "score"]
    },
    "cases": {
        "label": "Investigation Cases",
        "candidates": [
            "aml_investigation_cases.csv"
        ],
        "keywords": ["investigation", "cases"]
    },
    "network": {
        "label": "Transaction Network Analysis",
        "candidates": [
            "transaction_network_metrics.csv",
            "network_analysis_results.csv",
            "high_connectivity_accounts.csv",
            "transaction_network_report.csv"
        ],
        "keywords": ["network"]
    },
    "patterns": {
        "label": "Suspicious Pattern Analysis",
        "candidates": [
            "suspicious_transaction_report.csv",
            "suspicious_account_summary.csv"
        ],
        "keywords": ["suspicious", "pattern"]
    }
}


# ============================================================
# 3. DATA LOADING FUNCTIONS
# ============================================================

def locate_report(report_key):
    """
    Locate a report using known filenames first,
    then search for a matching filename.
    """

    config = REPORT_CONFIG[report_key]

    # Check the expected processed-data folder.
    for filename in config["candidates"]:
        file_path = PROCESSED_DIR / filename

        if file_path.exists():
            return file_path

    # Search other project folders if necessary.
    for folder in ["data", "reports", "output"]:
        search_folder = PROJECT_ROOT / folder

        if not search_folder.exists():
            continue

        for file_path in search_folder.rglob("*.csv"):
            filename = file_path.name.lower()

            if all(
                keyword in filename
                for keyword in config["keywords"]
            ):
                return file_path

    return None


@st.cache_data(ttl=30)
def load_report(report_key):
    """
    Load a CSV report safely.
    All columns are initially read as strings to avoid
    inconsistent data types in different CSV records.
    """

    file_path = locate_report(report_key)

    if file_path is None:
        return None, None, "File not found"

    try:
        df = pd.read_csv(
            file_path,
            dtype=str,
            keep_default_na=False
        )

        return df, str(file_path), None

    except Exception as error:
        return None, str(file_path), str(error)


def get_column(df, possible_names):
    """
    Find a column using a list of possible column names.
    Matching is case-insensitive.
    """

    if df is None or df.empty:
        return None

    column_lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible_names:
        if name.lower() in column_lookup:
            return column_lookup[name.lower()]

    return None


def get_numeric_column(df, possible_names):
    """
    Convert a selected column into numeric values.
    """

    column = get_column(df, possible_names)

    if column is None:
        return None, None

    values = pd.to_numeric(
        df[column].astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )

    return values, column


def show_report_status(report_key):
    """
    Display whether a report is available.
    """

    df, path, error = load_report(report_key)
    label = REPORT_CONFIG[report_key]["label"]

    if df is not None:
        st.success(f"{label}: Available")
        st.caption(f"Source: {path}")
        return df

    st.warning(f"{label}: Not available")

    if error and error != "File not found":
        st.caption(f"Loading issue: {error}")

    return None


# ============================================================
# 4. LOAD ALL REPORTS
# ============================================================

transactions, transaction_path, transaction_error = load_report(
    "transactions"
)

alerts, alert_path, alert_error = load_report(
    "alerts"
)

risk, risk_path, risk_error = load_report(
    "risk"
)

cases, case_path, case_error = load_report(
    "cases"
)

network, network_path, network_error = load_report(
    "network"
)

patterns, pattern_path, pattern_error = load_report(
    "patterns"
)


# ============================================================
# 5. METRIC CALCULATION FUNCTIONS
# ============================================================

def calculate_high_risk_customers(risk_df):
    """
    Count high-risk customers using a risk category
    or a numerical risk score.
    """

    if risk_df is None or risk_df.empty:
        return 0

    category_column = get_column(
        risk_df,
        ["risk_category", "risk_level", "customer_risk_level"]
    )

    if category_column:
        categories = (
            risk_df[category_column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        return int(categories.str.contains("high").sum())

    scores, score_column = get_numeric_column(
        risk_df,
        ["risk_score", "overall_risk_score", "customer_risk_score"]
    )

    if scores is not None:
        return int((scores >= 60).sum())

    return 0


def calculate_open_cases(case_df):
    """
    Count cases that have not been closed.
    """

    if case_df is None or case_df.empty:
        return 0

    status_column = get_column(
        case_df,
        ["status", "case_status", "investigation_status"]
    )

    if status_column is None:
        return 0

    statuses = (
        case_df[status_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return int((statuses != "closed").sum())


def calculate_high_priority_alerts(alert_df):
    """
    Count high-priority or high-severity alerts.
    """

    if alert_df is None or alert_df.empty:
        return 0

    priority_column = get_column(
        alert_df,
        ["priority", "severity", "risk_level", "alert_priority"]
    )

    if priority_column is None:
        return 0

    priorities = (
        alert_df[priority_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return int(
        priorities.str.contains("high|critical", regex=True).sum()
    )


# ============================================================
# 6. DASHBOARD HEADER
# ============================================================

st.title("🛡️ AML Intelligence Command Centre")

st.markdown(
    """
    **Centralised Financial Crime Monitoring and Risk Analysis**

    This dashboard consolidates the outputs of transaction monitoring,
    anomaly detection, customer risk assessment, network analysis
    and investigation management.
    """
)

st.divider()


# ============================================================
# 7. SIDEBAR
# ============================================================

st.sidebar.title("Dashboard Controls")

st.sidebar.write(
    "Use the refresh button after generating new reports "
    "from your individual AML modules."
)

if st.sidebar.button("🔄 Refresh Dashboard", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.divider()

st.sidebar.subheader("Project Information")

st.sidebar.write("Project: AML Intelligence")
st.sidebar.write("Application: Central Dashboard")
st.sidebar.write("Framework: Python + Streamlit")

st.sidebar.caption(
    "This is an educational decision-support prototype. "
    "It does not replace a bank's AML systems or compliance procedures."
)


# ============================================================
# 8. EXECUTIVE OVERVIEW
# ============================================================

total_transactions = (
    len(transactions)
    if transactions is not None
    else 0
)

total_alerts = (
    len(alerts)
    if alerts is not None
    else 0
)

total_customers = (
    len(risk)
    if risk is not None
    else 0
)

high_risk_customers = calculate_high_risk_customers(risk)

open_cases = calculate_open_cases(cases)

high_priority_alerts = calculate_high_priority_alerts(alerts)


st.subheader("Executive Overview")

metric_columns = st.columns(3)

with metric_columns[0]:
    st.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

with metric_columns[1]:
    st.metric(
        "Total Alerts",
        f"{total_alerts:,}"
    )

with metric_columns[2]:
    st.metric(
        "Customers Assessed",
        f"{total_customers:,}"
    )

metric_columns = st.columns(3)

with metric_columns[0]:
    st.metric(
        "High-Risk Customers",
        f"{high_risk_customers:,}"
    )

with metric_columns[1]:
    st.metric(
        "Open Investigation Cases",
        f"{open_cases:,}"
    )

with metric_columns[2]:
    st.metric(
        "High-Priority Alerts",
        f"{high_priority_alerts:,}"
    )


st.divider()


# ============================================================
# 9. DASHBOARD TABS
# ============================================================

overview_tab, transaction_tab, risk_tab, investigation_tab, network_tab, data_tab = st.tabs(
    [
        "📊 Executive Overview",
        "💳 Transaction Monitoring",
        "⚠️ Customer Risk",
        "📁 Investigations",
        "🔗 Network Analysis",
        "🗂️ Data Availability"
    ]
)


# ============================================================
# TAB 1: EXECUTIVE OVERVIEW
# ============================================================

with overview_tab:

    st.subheader("AML Monitoring Summary")

    left_column, right_column = st.columns(2)

    with left_column:

        st.markdown("**Alert Priority Distribution**")

        if alerts is not None and not alerts.empty:

            priority_column = get_column(
                alerts,
                ["priority", "severity", "risk_level", "alert_priority"]
            )

            if priority_column:
                priority_counts = (
                    alerts[priority_column]
                    .replace("", "Not specified")
                    .value_counts()
                )

                st.bar_chart(priority_counts)
            else:
                st.info(
                    "No recognised priority or severity column "
                    "was found in the alert report."
                )

        else:
            st.info("Alert report is not available.")

    with right_column:

        st.markdown("**Customer Risk Distribution**")

        if risk is not None and not risk.empty:

            category_column = get_column(
                risk,
                ["risk_category", "risk_level", "customer_risk_level"]
            )

            if category_column:

                risk_counts = (
                    risk[category_column]
                    .replace("", "Not specified")
                    .value_counts()
                )

                st.bar_chart(risk_counts)

            else:
                st.info(
                    "A risk category column was not found. "
                    "The risk score report is still available "
                    "in the Customer Risk tab."
                )

        else:
            st.info("Customer risk report is not available.")

    st.divider()

    st.markdown("**Latest Investigation Cases**")

    if cases is not None and not cases.empty:

        st.dataframe(
            cases.tail(10),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No investigation case report is available yet.")


# ============================================================
# TAB 2: TRANSACTION MONITORING
# ============================================================

with transaction_tab:

    st.subheader("Transaction Monitoring")

    if transactions is not None and not transactions.empty:

        st.write(
            f"Records available: {len(transactions):,}"
        )

        amount_values, amount_column = get_numeric_column(
            transactions,
            [
                "amount",
                "transaction_amount",
                "transaction_value",
                "value"
            ]
        )

        if amount_values is not None:

            valid_amounts = amount_values.dropna()

            if not valid_amounts.empty:

                st.metric(
                    "Total Transaction Value",
                    f"{valid_amounts.sum():,.2f}"
                )

                st.metric(
                    "Average Transaction Value",
                    f"{valid_amounts.mean():,.2f}"
                )

                st.markdown("**Transaction Amount Distribution**")

                st.bar_chart(valid_amounts.reset_index(drop=True))

        st.markdown("**Processed Transaction Records**")

        st.dataframe(
            transactions,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Transaction Data",
            data=transactions.to_csv(index=False).encode("utf-8"),
            file_name="dashboard_transactions.csv",
            mime="text/csv"
        )

    else:
        st.warning(
            "Processed transaction data is not available. "
            "Run your data preprocessing module first."
        )

    st.divider()

    st.subheader("Suspicious Transaction Alerts")

    if alerts is not None and not alerts.empty:

        st.dataframe(
            alerts,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download AML Alerts",
            data=alerts.to_csv(index=False).encode("utf-8"),
            file_name="dashboard_aml_alerts.csv",
            mime="text/csv"
        )

    else:
        st.info("No AML alert report has been generated yet.")


# ============================================================
# TAB 3: CUSTOMER RISK ANALYSIS
# ============================================================

with risk_tab:

    st.subheader("Customer Risk Assessment")

    if risk is not None and not risk.empty:

        score_values, score_column = get_numeric_column(
            risk,
            [
                "risk_score",
                "overall_risk_score",
                "customer_risk_score"
            ]
        )

        category_column = get_column(
            risk,
            ["risk_category", "risk_level", "customer_risk_level"]
        )

        if score_values is not None:

            valid_scores = score_values.dropna()

            if not valid_scores.empty:

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Average Risk Score",
                        f"{valid_scores.mean():.2f}"
                    )

                with col2:
                    st.metric(
                        "Maximum Risk Score",
                        f"{valid_scores.max():.2f}"
                    )

                with col3:
                    st.metric(
                        "Customers with Score >= 60",
                        int((valid_scores >= 60).sum())
                    )

                st.markdown("**Customer Risk Scores**")

                st.bar_chart(valid_scores.reset_index(drop=True))

        if category_column:

            st.markdown("**Risk Category Distribution**")

            risk_counts = (
                risk[category_column]
                .replace("", "Not specified")
                .value_counts()
            )

            st.bar_chart(risk_counts)

        st.markdown("**Customer Risk Register**")

        st.dataframe(
            risk,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Customer Risk Report",
            data=risk.to_csv(index=False).encode("utf-8"),
            file_name="dashboard_customer_risk.csv",
            mime="text/csv"
        )

    else:
        st.warning(
            "Customer risk data is unavailable. "
            "Run your risk-scoring module first."
        )


# ============================================================
# TAB 4: INVESTIGATION MANAGEMENT
# ============================================================

with investigation_tab:

    st.subheader("Investigation Case Management")

    if cases is not None and not cases.empty:

        status_column = get_column(
            cases,
            ["status", "case_status", "investigation_status"]
        )

        if status_column:

            st.markdown("**Investigation Status Distribution**")

            status_counts = (
                cases[status_column]
                .replace("", "Not specified")
                .value_counts()
            )

            st.bar_chart(status_counts)

        priority_column = get_column(
            cases,
            ["priority", "severity", "case_priority"]
        )

        if priority_column:

            st.markdown("**Case Priority Distribution**")

            priority_counts = (
                cases[priority_column]
                .replace("", "Not specified")
                .value_counts()
            )

            st.bar_chart(priority_counts)

        st.markdown("**Complete Investigation Register**")

        st.dataframe(
            cases,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Investigation Register",
            data=cases.to_csv(index=False).encode("utf-8"),
            file_name="dashboard_investigation_cases.csv",
            mime="text/csv"
        )

    else:
        st.warning(
            "Investigation cases are not available. "
            "Create a case using your case-management module first."
        )


# ============================================================
# TAB 5: TRANSACTION NETWORK ANALYSIS
# ============================================================

with network_tab:

    st.subheader("Transaction Network Analysis")

    if network is not None and not network.empty:

        st.write(
            f"Network report records available: {len(network):,}"
        )

        st.markdown("**Network Analysis Results**")

        st.dataframe(
            network,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Network Analysis Report",
            data=network.to_csv(index=False).encode("utf-8"),
            file_name="dashboard_network_analysis.csv",
            mime="text/csv"
        )

    else:
        st.info(
            "Network analysis report has not been detected. "
            "Run the transaction network analysis module and "
            "save its output in the processed-data folder."
        )

    st.divider()

    st.subheader("Suspicious Pattern Analysis")

    if patterns is not None and not patterns.empty:

        st.dataframe(
            patterns,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Suspicious Pattern Report",
            data=patterns.to_csv(index=False).encode("utf-8"),
            file_name="dashboard_suspicious_patterns.csv",
            mime="text/csv"
        )

    else:
        st.info(
            "No separate suspicious-pattern report was detected."
        )


# ============================================================
# TAB 6: DATA AVAILABILITY
# ============================================================

with data_tab:

    st.subheader("Project Data Availability")

    report_keys = [
        "transactions",
        "alerts",
        "risk",
        "cases",
        "network",
        "patterns"
    ]

    availability_records = []

    for key in report_keys:

        df, path, error = load_report(key)

        availability_records.append({
            "Report": REPORT_CONFIG[key]["label"],
            "Status": (
                "Available"
                if df is not None
                else "Missing or unreadable"
            ),
            "Records": (
                len(df)
                if df is not None
                else 0
            ),
            "File Location": (
                path
                if path is not None
                else "Not found"
            )
        })

    availability_df = pd.DataFrame(availability_records)

    st.dataframe(
        availability_df,
        use_container_width=True,
        hide_index=True
    )

    available_count = int(
        (availability_df["Status"] == "Available").sum()
    )

    missing_count = len(availability_df) - available_count

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Reports Available",
            available_count
        )

    with col2:
        st.metric(
            "Reports Missing",
            missing_count
        )

    st.divider()

    st.markdown("**Expected Processed Data Folder**")

    st.code(str(PROCESSED_DIR), language="text")

    st.markdown(
        """
        If a report is missing:

        1. Open the relevant individual AML module.
        2. Run its analysis.
        3. Generate and save its CSV output.
        4. Return to this dashboard.
        5. Click **Refresh Dashboard** in the sidebar.
        """
    )


# ============================================================
# 10. FOOTER
# ============================================================

st.divider()

st.caption(
    "AML Intelligence | Central Dashboard | Educational Portfolio Project"
)

st.caption(
    "Risk scores, alerts and classifications are illustrative. "
    "They should not be interpreted as validated regulatory "
    "or institutional AML decisions."
)
