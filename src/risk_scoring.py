
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed"

ANOMALY_FILE = DATA_PATH / "anomaly_detection_results.csv"

ALERT_FILE = DATA_PATH / "aml_monitoring_alerts.csv"

OUTPUT_FILE = DATA_PATH / "customer_risk_scores.csv"


# Illustrative scoring weights.
# These are not regulatory or bank-approved weights.

RISK_WEIGHTS = {
    "transaction_volume": 0.15,
    "high_value_activity": 0.20,
    "aml_alerts": 0.30,
    "anomalies": 0.25,
    "geographic_exposure": 0.10
}


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_data():

    if not ANOMALY_FILE.exists():
        raise FileNotFoundError(
            "Anomaly results not found. "
            "Run anomaly_detection.py first."
        )

    transactions = pd.read_csv(ANOMALY_FILE)

    required_columns = [
        "transaction_id",
        "customer_id",
        "transaction_amount",
        "country",
        "is_anomaly"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in transactions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in anomaly file: {missing_columns}"
        )

    transactions["transaction_amount"] = pd.to_numeric(
        transactions["transaction_amount"],
        errors="coerce"
    )

    transactions = transactions.dropna(
        subset=["customer_id", "transaction_amount"]
    )

    if ALERT_FILE.exists():

        alerts = pd.read_csv(ALERT_FILE)

    else:

        alerts = pd.DataFrame(
            columns=[
                "transaction_id",
                "customer_id",
                "detection_rule",
                "severity"
            ]
        )

    return transactions, alerts


# --------------------------------------------------
# 3. IDENTIFY HIGH-VALUE TRANSACTIONS
# --------------------------------------------------

def identify_high_value_transactions(transactions):

    transactions = transactions.copy()

    # Use the 95th percentile as an illustrative
    # high-value threshold for this dataset.

    threshold = transactions[
        "transaction_amount"
    ].quantile(0.95)

    transactions["is_high_value"] = (
        transactions["transaction_amount"] > threshold
    )

    print(
        f"Illustrative high-value threshold: {threshold:.2f}"
    )

    return transactions


# --------------------------------------------------
# 4. CUSTOMER-LEVEL FEATURE ENGINEERING
# --------------------------------------------------

def create_customer_features(transactions, alerts):

    customer_features = (
        transactions
        .groupby("customer_id")
        .agg(
            transaction_count=(
                "transaction_id",
                "count"
            ),

            total_transaction_value=(
                "transaction_amount",
                "sum"
            ),

            average_transaction_value=(
                "transaction_amount",
                "mean"
            ),

            maximum_transaction_value=(
                "transaction_amount",
                "max"
            ),

            high_value_count=(
                "is_high_value",
                "sum"
            ),

            unique_countries=(
                "country",
                "nunique"
            ),

            anomaly_count=(
                "is_anomaly",
                "sum"
            )
        )
        .reset_index()
    )

    # Count rule-based alerts for each customer.

    if not alerts.empty and "customer_id" in alerts.columns:

        alert_counts = (
            alerts
            .groupby("customer_id")
            .agg(
                alert_count=(
                    "customer_id",
                    "size"
                )
            )
            .reset_index()
        )

        customer_features = customer_features.merge(
            alert_counts,
            on="customer_id",
            how="left"
        )

    else:

        customer_features["alert_count"] = 0

    customer_features["alert_count"] = (
        customer_features["alert_count"]
        .fillna(0)
    )

    return customer_features


# --------------------------------------------------
# 5. CALCULATE INDIVIDUAL RISK COMPONENTS
# --------------------------------------------------

def calculate_risk_components(df):

    df = df.copy()

    # Component 1: Transaction volume.
    # A higher transaction count increases this score.

    df["transaction_volume_score"] = (
        df["transaction_count"] / 20 * 100
    ).clip(upper=100)

    # Component 2: High-value activity.
    # Measures the proportion of high-value transactions.

    df["high_value_activity_score"] = (
        df["high_value_count"]
        / df["transaction_count"]
        * 100
    )

    df["high_value_activity_score"] = (
        df["high_value_activity_score"] * 5
    ).clip(upper=100)

    # Component 3: Rule-based AML alerts.

    df["aml_alert_score"] = (
        df["alert_count"] / 5 * 100
    ).clip(upper=100)

    # Component 4: Machine-learning/statistical anomalies.

    df["anomaly_score"] = (
        df["anomaly_count"] / 5 * 100
    ).clip(upper=100)

    # Component 5: Geographic exposure.
    # Multiple countries are a contextual indicator,
    # not evidence of suspicious activity by themselves.

    df["geographic_exposure_score"] = (
        (df["unique_countries"] - 1) / 4 * 100
    ).clip(lower=0, upper=100)

    return df


# --------------------------------------------------
# 6. CALCULATE OVERALL CUSTOMER RISK SCORE
# --------------------------------------------------

def calculate_overall_risk_score(df):

    df = df.copy()

    df["customer_risk_score"] = (

        df["transaction_volume_score"]
        * RISK_WEIGHTS["transaction_volume"]

        +

        df["high_value_activity_score"]
        * RISK_WEIGHTS["high_value_activity"]

        +

        df["aml_alert_score"]
        * RISK_WEIGHTS["aml_alerts"]

        +

        df["anomaly_score"]
        * RISK_WEIGHTS["anomalies"]

        +

        df["geographic_exposure_score"]
        * RISK_WEIGHTS["geographic_exposure"]

    )

    df["customer_risk_score"] = (
        df["customer_risk_score"].round(2)
    )

    return df


# --------------------------------------------------
# 7. CLASSIFY CUSTOMERS BY RISK LEVEL
# --------------------------------------------------

def classify_customer_risk(df):

    df = df.copy()

    def classify(score):

        if score >= 70:
            return "High"

        elif score >= 40:
            return "Medium"

        else:
            return "Low"

    df["risk_category"] = (
        df["customer_risk_score"].apply(classify)
    )

    return df


# --------------------------------------------------
# 8. GENERATE FINAL CUSTOMER RISK PROFILE
# --------------------------------------------------

def generate_customer_risk_profiles(
    transactions,
    alerts
):

    transactions = identify_high_value_transactions(
        transactions
    )

    customer_features = create_customer_features(
        transactions,
        alerts
    )

    customer_features = calculate_risk_components(
        customer_features
    )

    customer_features = calculate_overall_risk_score(
        customer_features
    )

    customer_features = classify_customer_risk(
        customer_features
    )

    customer_features = customer_features.sort_values(
        "customer_risk_score",
        ascending=False
    )

    return customer_features


# --------------------------------------------------
# 9. SAVE CUSTOMER RISK RESULTS
# --------------------------------------------------

def save_customer_risk_scores(df):

    DATA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nCustomer risk scores saved to: {OUTPUT_FILE}"
    )


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    transactions, alerts = load_data()

    risk_profiles = generate_customer_risk_profiles(
        transactions,
        alerts
    )

    save_customer_risk_scores(risk_profiles)

    print("\nCUSTOMER RISK SCORING SUMMARY")

    print("-----------------------------")

    print(
        "Total customers:",
        len(risk_profiles)
    )

    print(
        "\nCustomers by risk category:"
    )

    print(
        risk_profiles["risk_category"].value_counts()
    )

    print("\nTOP 10 HIGH-RISK CUSTOMERS")

    print(
        risk_profiles[
            [
                "customer_id",
                "transaction_count",
                "alert_count",
                "anomaly_count",
                "customer_risk_score",
                "risk_category"
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("\nCUSTOMER RISK SCORING COMPLETED.")
