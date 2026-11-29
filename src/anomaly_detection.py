
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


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

# Illustrative thresholds for this synthetic project
Z_SCORE_THRESHOLD = 3

IQR_MULTIPLIER = 1.5

CONTAMINATION_RATE = 0.03


# --------------------------------------------------
# 2. LOAD TRANSACTION DATA
# --------------------------------------------------

def load_transaction_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed transaction data not found. "
            "Run data_preprocessing.py first."
        )

    df = pd.read_csv(DATA_PATH)

    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"],
        errors="coerce"
    )

    df["transaction_amount"] = pd.to_numeric(
        df["transaction_amount"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "transaction_date",
            "transaction_amount",
            "customer_id"
        ]
    )

    df = df[df["transaction_amount"] > 0].copy()

    return df


# --------------------------------------------------
# 3. STATISTICAL FEATURE ENGINEERING
# --------------------------------------------------

def create_features(df):

    df = df.copy()

    df["transaction_hour"] = (
        df["transaction_date"].dt.hour
    )

    df["transaction_day"] = (
        df["transaction_date"].dt.dayofweek
    )

    df["log_transaction_amount"] = np.log1p(
        df["transaction_amount"]
    )

    df["customer_transaction_count"] = (
        df.groupby("customer_id")["transaction_id"]
        .transform("count")
    )

    return df


# --------------------------------------------------
# 4. Z-SCORE ANOMALY DETECTION
# --------------------------------------------------

def detect_z_score_anomalies(df):

    df = df.copy()

    mean_amount = df["transaction_amount"].mean()

    std_amount = df["transaction_amount"].std()

    if pd.isna(std_amount) or std_amount == 0:
        df["z_score"] = 0.0
        df["z_score_anomaly"] = False
        return df

    df["z_score"] = (
        df["transaction_amount"] - mean_amount
    ) / std_amount

    df["z_score_anomaly"] = (
        df["z_score"].abs() > Z_SCORE_THRESHOLD
    )

    return df


# --------------------------------------------------
# 5. IQR ANOMALY DETECTION
# --------------------------------------------------

def detect_iqr_anomalies(df):

    df = df.copy()

    q1 = df["transaction_amount"].quantile(0.25)

    q3 = df["transaction_amount"].quantile(0.75)

    iqr = q3 - q1

    upper_limit = q3 + (
        IQR_MULTIPLIER * iqr
    )

    lower_limit = q1 - (
        IQR_MULTIPLIER * iqr
    )

    df["iqr_upper_limit"] = upper_limit

    df["iqr_anomaly"] = (
        (df["transaction_amount"] > upper_limit)
        |
        (df["transaction_amount"] < lower_limit)
    )

    return df


# --------------------------------------------------
# 6. ISOLATION FOREST ANOMALY DETECTION
# --------------------------------------------------

def detect_isolation_forest_anomalies(df):

    df = df.copy()

    features = [
        "log_transaction_amount",
        "transaction_hour",
        "transaction_day",
        "customer_transaction_count"
    ]

    model_data = df[features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    model_data = model_data.fillna(
        model_data.median()
    )

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        model_data
    )

    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION_RATE,
        random_state=42
    )

    predictions = model.fit_predict(
        scaled_features
    )

    df["isolation_forest_anomaly"] = (
        predictions == -1
    )

    # Lower scores indicate more anomalous observations.
    df["isolation_forest_score"] = (
        model.decision_function(scaled_features)
    )

    return df


# --------------------------------------------------
# 7. COMBINE ANOMALY DETECTION RESULTS
# --------------------------------------------------

def run_anomaly_detection(df):

    df = create_features(df)

    df = detect_z_score_anomalies(df)

    df = detect_iqr_anomalies(df)

    df = detect_isolation_forest_anomalies(df)

    anomaly_columns = [
        "z_score_anomaly",
        "iqr_anomaly",
        "isolation_forest_anomaly"
    ]

    df["anomaly_methods_triggered"] = (
        df[anomaly_columns].sum(axis=1)
    )

    df["is_anomaly"] = (
        df["anomaly_methods_triggered"] >= 1
    )

    return df


# --------------------------------------------------
# 8. SAVE ANOMALY RESULTS
# --------------------------------------------------

def save_anomaly_results(df):

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_PATH
        / "anomaly_detection_results.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nAnomaly results saved to: {output_file}"
    )


# --------------------------------------------------
# 9. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    transactions = load_transaction_data()

    results = run_anomaly_detection(
        transactions
    )

    save_anomaly_results(results)

    print("\nANOMALY DETECTION SUMMARY")

    print("-------------------------")

    print(
        "Total transactions:",
        len(results)
    )

    print(
        "Z-score anomalies:",
        results["z_score_anomaly"].sum()
    )

    print(
        "IQR anomalies:",
        results["iqr_anomaly"].sum()
    )

    print(
        "Isolation Forest anomalies:",
        results["isolation_forest_anomaly"].sum()
    )

    print(
        "Transactions flagged by at least one method:",
        results["is_anomaly"].sum()
    )

    print("\nTOP ANOMALOUS TRANSACTIONS")

    print(
        results[
            results["is_anomaly"]
        ][
            [
                "transaction_id",
                "customer_id",
                "transaction_amount",
                "z_score",
                "isolation_forest_score",
                "anomaly_methods_triggered"
            ]
        ]
        .sort_values(
            "anomaly_methods_triggered",
            ascending=False
        )
        .head(10)
        .to_string(index=False)
    )

    print("\nANOMALY DETECTION COMPLETED.")
