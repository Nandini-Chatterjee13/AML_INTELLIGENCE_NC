
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions.csv"
)

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed"

# Illustrative monitoring parameters.
# These are not legal or regulatory thresholds.

STRUCTURING_THRESHOLD = 10000
STRUCTURING_MIN_COUNT = 3

RAPID_MOVEMENT_HOURS = 24

HIGH_FREQUENCY_WINDOW = "1h"
HIGH_FREQUENCY_MIN_COUNT = 5

DORMANCY_DAYS = 30
DORMANCY_MIN_AMOUNT = 20000

MINIMUM_HISTORY = 5
UNUSUAL_AMOUNT_IQR_MULTIPLIER = 3


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_transaction_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed transaction dataset not found. "
            "Run data_preprocessing.py first."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "transaction_id",
        "customer_id",
        "sender_account",
        "receiver_account",
        "transaction_amount",
        "transaction_date"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"],
        errors="coerce"
    )

    df["transaction_amount"] = pd.to_numeric(
        df["transaction_amount"],
        errors="coerce"
    )

    if df[
        ["transaction_date", "transaction_amount"]
    ].isna().any().any():

        raise ValueError(
            "Invalid dates or transaction amounts detected."
        )

    if (df["transaction_amount"] <= 0).any():
        raise ValueError(
            "Transaction amounts must be positive."
        )

    if df["transaction_id"].duplicated().any():
        raise ValueError(
            "Duplicate transaction IDs detected."
        )

    return df.sort_values(
        "transaction_date"
    ).reset_index(drop=True)


# --------------------------------------------------
# 3. STANDARDISE ALERT OUTPUT
# --------------------------------------------------

def create_alert(
    transaction_id,
    customer_id,
    detection_rule,
    severity,
    evidence,
    alert_date
):

    return {
        "transaction_id": transaction_id,
        "customer_id": customer_id,
        "detection_rule": detection_rule,
        "severity": severity,
        "evidence": evidence,
        "alert_date": alert_date
    }


# --------------------------------------------------
# 4. RULE 1: STRUCTURING INDICATORS
# --------------------------------------------------

def detect_structuring(
    df,
    threshold=STRUCTURING_THRESHOLD,
    minimum_count=STRUCTURING_MIN_COUNT
):

    alerts = []

    for customer_id, group in df.groupby("customer_id"):

        group = group.sort_values(
            "transaction_date"
        ).copy()

        # Examine each customer's preceding 24-hour window.
        for index, row in group.iterrows():

            window_start = (
                row["transaction_date"]
                - pd.Timedelta(hours=24)
            )

            window = group[
                (group["transaction_date"] > window_start)
                & (
                    group["transaction_date"]
                    <= row["transaction_date"]
                )
                & (
                    group["transaction_amount"] < threshold
                )
            ]

            if (
                row["transaction_amount"] < threshold
                and len(window) >= minimum_count
            ):

                alerts.append(
                    create_alert(
                        row["transaction_id"],
                        customer_id,
                        "Structuring Indicators",
                        "High",
                        (
                            f"{len(window)} transactions below "
                            f"{threshold:,.2f} within 24 hours."
                        ),
                        row["transaction_date"]
                    )
                )

    return alerts


# --------------------------------------------------
# 5. RULE 2: RAPID MOVEMENT OF FUNDS
# --------------------------------------------------

def detect_rapid_fund_movement(
    df,
    maximum_hours=RAPID_MOVEMENT_HOURS
):

    alerts = []

    incoming = df[
        [
            "transaction_id",
            "receiver_account",
            "transaction_amount",
            "transaction_date"
        ]
    ].rename(
        columns={
            "transaction_id": "incoming_transaction_id",
            "receiver_account": "linked_account",
            "transaction_amount": "incoming_amount",
            "transaction_date": "incoming_date"
        }
    )

    outgoing = df[
        [
            "transaction_id",
            "customer_id",
            "sender_account",
            "transaction_amount",
            "transaction_date"
        ]
    ].rename(
        columns={
            "transaction_id": "outgoing_transaction_id",
            "sender_account": "linked_account",
            "transaction_amount": "outgoing_amount",
            "transaction_date": "outgoing_date"
        }
    )

    # Link an incoming transaction to a later
    # outgoing transaction from the same account.

    matched = incoming.merge(
        outgoing,
        on="linked_account",
        how="inner"
    )

    time_difference = (
        matched["outgoing_date"]
        - matched["incoming_date"]
    )

    matched = matched[
        (time_difference >= pd.Timedelta(seconds=0))
        & (
            time_difference
            <= pd.Timedelta(hours=maximum_hours)
        )
        & (
            matched["outgoing_transaction_id"]
            != matched["incoming_transaction_id"]
        )
        & (
            matched["outgoing_amount"]
            <= matched["incoming_amount"]
        )
    ]

    # Avoid duplicate alerts for the same outgoing transaction.

    matched = matched.sort_values(
        "incoming_date"
    ).drop_duplicates(
        subset=["outgoing_transaction_id"]
    )

    for _, row in matched.iterrows():

        hours_taken = (
            row["outgoing_date"] - row["incoming_date"]
        ).total_seconds() / 3600

        alerts.append(
            create_alert(
                row["outgoing_transaction_id"],
                row["customer_id"],
                "Rapid Movement of Funds",
                "High",
                (
                    f"Account {row['linked_account']} received "
                    f"{row['incoming_amount']:,.2f} and sent "
                    f"{row['outgoing_amount']:,.2f} onwards "
                    f"within {hours_taken:.2f} hours."
                ),
                row["outgoing_date"]
            )
        )

    return alerts


# --------------------------------------------------
# 6. RULE 3: HIGH TRANSACTION FREQUENCY
# --------------------------------------------------

def detect_high_frequency(
    df,
    window=HIGH_FREQUENCY_WINDOW,
    minimum_count=HIGH_FREQUENCY_MIN_COUNT
):

    alerts = []

    for customer_id, group in df.groupby("customer_id"):

        group = group.sort_values(
            "transaction_date"
        ).copy()

        group = group.set_index(
            "transaction_date"
        )

        rolling_counts = (
            group["transaction_id"]
            .rolling(window)
            .count()
        )

        for position, count in enumerate(rolling_counts):

            if count >= minimum_count:

                row = group.iloc[position]

                alerts.append(
                    create_alert(
                        row["transaction_id"],
                        customer_id,
                        "High Transaction Frequency",
                        "Medium",
                        (
                            f"{int(count)} transactions detected "
                            f"within a rolling {window} window."
                        ),
                        row.name
                    )
                )

    return alerts


# --------------------------------------------------
# 7. RULE 4: DORMANT ACCOUNT REACTIVATION
# --------------------------------------------------

def detect_dormant_reactivation(
    df,
    inactivity_days=DORMANCY_DAYS,
    minimum_amount=DORMANCY_MIN_AMOUNT
):

    alerts = []

    for customer_id, group in df.groupby("customer_id"):

        group = group.sort_values(
            "transaction_date"
        ).copy()

        previous_date = group[
            "transaction_date"
        ].shift(1)

        inactivity_period = (
            group["transaction_date"] - previous_date
        )

        dormant_transactions = group[
            (inactivity_period >= pd.Timedelta(days=inactivity_days))
            & (
                group["transaction_amount"] >= minimum_amount
            )
        ]

        for _, row in dormant_transactions.iterrows():

            days_inactive = (
                row["transaction_date"]
                - previous_date.loc[row.name]
            ).days

            alerts.append(
                create_alert(
                    row["transaction_id"],
                    customer_id,
                    "Dormant Account Reactivation",
                    "High",
                    (
                        f"Transaction of "
                        f"{row['transaction_amount']:,.2f} "
                        f"following {days_inactive} days "
                        f"of customer inactivity."
                    ),
                    row["transaction_date"]
                )
            )

    return alerts


# --------------------------------------------------
# 8. RULE 5: UNUSUAL TRANSACTION AMOUNT
# --------------------------------------------------

def detect_unusual_amount(
    df,
    minimum_history=MINIMUM_HISTORY,
    multiplier=UNUSUAL_AMOUNT_IQR_MULTIPLIER
):

    alerts = []

    for customer_id, group in df.groupby("customer_id"):

        group = group.sort_values(
            "transaction_date"
        ).copy()

        previous_amounts = []

        for _, row in group.iterrows():

            # Use only transactions occurring before
            # the current transaction.

            if len(previous_amounts) >= minimum_history:

                history = pd.Series(
                    previous_amounts
                )

                q1 = history.quantile(0.25)
                q3 = history.quantile(0.75)

                iqr = q3 - q1

                upper_limit = q3 + multiplier * iqr

                if row["transaction_amount"] > upper_limit:

                    alerts.append(
                        create_alert(
                            row["transaction_id"],
                            customer_id,
                            "Unusual Transaction Amount",
                            "Medium",
                            (
                                f"Amount "
                                f"{row['transaction_amount']:,.2f} "
                                f"exceeds customer's historical "
                                f"IQR-based upper limit of "
                                f"{upper_limit:,.2f}."
                            ),
                            row["transaction_date"]
                        )
                    )

            previous_amounts.append(
                row["transaction_amount"]
            )

    return alerts


# --------------------------------------------------
# 9. RUN ALL MONITORING RULES
# --------------------------------------------------

def run_transaction_monitoring(df):

    all_alerts = []

    monitoring_rules = [
        detect_structuring,
        detect_rapid_fund_movement,
        detect_high_frequency,
        detect_dormant_reactivation,
        detect_unusual_amount
    ]

    for rule in monitoring_rules:

        print(f"Running: {rule.__name__}")

        rule_alerts = rule(df)

        print(
            f"Alerts generated: {len(rule_alerts)}"
        )

        all_alerts.extend(rule_alerts)

    alerts_df = pd.DataFrame(
        all_alerts,
        columns=[
            "transaction_id",
            "customer_id",
            "detection_rule",
            "severity",
            "evidence",
            "alert_date"
        ]
    )

    if not alerts_df.empty:

        alerts_df = alerts_df.sort_values(
            "alert_date"
        ).reset_index(drop=True)

    return alerts_df


# --------------------------------------------------
# 10. SAVE MONITORING ALERTS
# --------------------------------------------------

def save_alerts(alerts_df):

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_PATH / "aml_monitoring_alerts.csv"
    )

    alerts_df.to_csv(
        output_file,
        index=False
    )

    return output_file


# --------------------------------------------------
# 11. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    transactions = load_transaction_data()

    print("\nAML TRANSACTION MONITORING STARTED")

    alerts = run_transaction_monitoring(
        transactions
    )

    saved_file = save_alerts(
        alerts
    )

    print("\n========== MONITORING SUMMARY ==========")

    print(
        f"Total transactions analysed: {len(transactions):,}"
    )

    print(
        f"Total alerts generated: {len(alerts):,}"
    )

    if not alerts.empty:

        print("\nAlerts by detection rule:")

        print(
            alerts["detection_rule"]
            .value_counts()
            .to_string()
        )

        print("\nAlerts by severity:")

        print(
            alerts["severity"]
            .value_counts()
            .to_string()
        )

        print("\nSample alerts:")

        print(
            alerts.head(10).to_string(index=False)
        )

    else:

        print(
            "\nNo transactions met the configured monitoring rules."
        )

    print(f"\nAlert file saved at: {saved_file}")

    print("\nAML MONITORING COMPLETED.")
