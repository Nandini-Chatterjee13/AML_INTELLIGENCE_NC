import pandas as pd
import os

files = [
    "processed_transactions.csv",
    "aml_monitoring_alerts.csv",
    "anomaly_detection_results.csv",
    "customer_risk_scores.csv",
    "aml_investigation_cases.csv",
    "investigation_audit_log.csv"
]

folder = "data/processed"

for file in files:
    path = os.path.join(folder, file)

    print("\n" + "=" * 60)
    print(f"FILE: {file}")
    print("=" * 60)

    if os.path.exists(path):
        df = pd.read_csv(path)

        print("Columns:", df.columns.tolist())
        print("\nFirst 5 records:")
        print(df.head())
        print("\nShape:", df.shape)
    else:
        print("File not found.")
