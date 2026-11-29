
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions.csv"
)

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed"

CHART_PATH = PROJECT_ROOT / "visualisations"


# --------------------------------------------------
# 2. LOAD TRANSACTION DATA
# --------------------------------------------------

def load_transaction_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed transaction dataset not found. "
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

    if df.empty:
        raise ValueError("The transaction dataset is empty.")

    return df


# --------------------------------------------------
# 3. GENERAL TRANSACTION SUMMARY
# --------------------------------------------------

def transaction_summary(df):

    summary = {
        "Total Transactions": len(df),
        "Unique Customers": df["customer_id"].nunique(),
        "Unique Sender Accounts": df["sender_account"].nunique(),
        "Unique Receiver Accounts": df["receiver_account"].nunique(),
        "Total Transaction Value": df["transaction_amount"].sum(),
        "Average Transaction Value": df["transaction_amount"].mean(),
        "Median Transaction Value": df["transaction_amount"].median(),
        "Maximum Transaction Value": df["transaction_amount"].max(),
        "Minimum Transaction Value": df["transaction_amount"].min()
    }

    return summary


# --------------------------------------------------
# 4. CUSTOMER-LEVEL ANALYSIS
# --------------------------------------------------

def customer_analysis(df):

    customer_summary = (
        df.groupby("customer_id")
        .agg(
            transaction_count=("transaction_id", "count"),
            total_transaction_value=("transaction_amount", "sum"),
            average_transaction_value=("transaction_amount", "mean"),
            maximum_transaction_value=("transaction_amount", "max")
        )
        .reset_index()
    )

    customer_summary = customer_summary.sort_values(
        by="transaction_count",
        ascending=False
    )

    return customer_summary


# --------------------------------------------------
# 5. TRANSACTION TYPE ANALYSIS
# --------------------------------------------------

def transaction_type_analysis(df):

    type_summary = (
        df.groupby("transaction_type")
        .agg(
            transaction_count=("transaction_id", "count"),
            total_value=("transaction_amount", "sum"),
            average_value=("transaction_amount", "mean")
        )
        .reset_index()
    )

    type_summary = type_summary.sort_values(
        by="transaction_count",
        ascending=False
    )

    return type_summary


# --------------------------------------------------
# 6. GEOGRAPHIC ANALYSIS
# --------------------------------------------------

def geographic_analysis(df):

    country_summary = (
        df.groupby("country")
        .agg(
            transaction_count=("transaction_id", "count"),
            total_value=("transaction_amount", "sum"),
            average_value=("transaction_amount", "mean")
        )
        .reset_index()
    )

    country_summary = country_summary.sort_values(
        by="total_value",
        ascending=False
    )

    return country_summary


# --------------------------------------------------
# 7. DAILY TRANSACTION ANALYSIS
# --------------------------------------------------

def daily_transaction_analysis(df):

    daily_summary = (
        df.set_index("transaction_date")
        .resample("D")
        .agg(
            transaction_count=("transaction_id", "count"),
            total_transaction_value=("transaction_amount", "sum")
        )
        .reset_index()
    )

    return daily_summary


# --------------------------------------------------
# 8. HIGH-VALUE TRANSACTION ANALYSIS
# --------------------------------------------------

def high_value_transaction_analysis(df):

    threshold = df["transaction_amount"].quantile(0.99)

    high_value_transactions = df[
        df["transaction_amount"] >= threshold
    ].copy()

    return threshold, high_value_transactions


# --------------------------------------------------
# 9. VISUALISATIONS
# --------------------------------------------------

def generate_visualisations(
    df,
    customer_summary,
    type_summary,
    country_summary,
    daily_summary
):

    CHART_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    # Chart 1: Transaction amount distribution

    plt.figure(figsize=(10, 5))

    sns.histplot(
        data=df,
        x="transaction_amount",
        bins=40,
        kde=True
    )

    plt.title("Distribution of Transaction Amounts")
    plt.xlabel("Transaction Amount")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        CHART_PATH / "transaction_distribution.png"
    )

    plt.close()


    # Chart 2: Top 10 customers by transaction count

    top_customers = customer_summary.head(10)

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=top_customers,
        x="transaction_count",
        y="customer_id"
    )

    plt.title("Top 10 Customers by Transaction Count")
    plt.xlabel("Number of Transactions")
    plt.ylabel("Customer ID")

    plt.tight_layout()

    plt.savefig(
        CHART_PATH / "top_customers.png"
    )

    plt.close()


    # Chart 3: Transaction type distribution

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=type_summary,
        x="transaction_type",
        y="transaction_count"
    )

    plt.title("Transactions by Type")
    plt.xlabel("Transaction Type")
    plt.ylabel("Number of Transactions")

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        CHART_PATH / "transaction_types.png"
    )

    plt.close()


    # Chart 4: Transaction value by country

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=country_summary,
        x="total_value",
        y="country"
    )

    plt.title("Total Transaction Value by Country")
    plt.xlabel("Total Transaction Value")
    plt.ylabel("Country")

    plt.tight_layout()

    plt.savefig(
        CHART_PATH / "country_analysis.png"
    )

    plt.close()


    # Chart 5: Daily transaction activity

    plt.figure(figsize=(12, 5))

    plt.plot(
        daily_summary["transaction_date"],
        daily_summary["transaction_count"]
    )

    plt.title("Daily Transaction Volume")
    plt.xlabel("Date")
    plt.ylabel("Number of Transactions")

    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.savefig(
        CHART_PATH / "daily_transaction_trend.png"
    )

    plt.close()

    print("\nAll visualisations generated successfully.")


# --------------------------------------------------
# 10. SAVE ANALYTICAL OUTPUTS
# --------------------------------------------------

def save_analysis_outputs(
    customer_summary,
    type_summary,
    country_summary,
    daily_summary,
    high_value_transactions
):

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    customer_summary.to_csv(
        OUTPUT_PATH / "customer_analysis.csv",
        index=False
    )

    type_summary.to_csv(
        OUTPUT_PATH / "transaction_type_analysis.csv",
        index=False
    )

    country_summary.to_csv(
        OUTPUT_PATH / "geographic_analysis.csv",
        index=False
    )

    daily_summary.to_csv(
        OUTPUT_PATH / "daily_transaction_analysis.csv",
        index=False
    )

    high_value_transactions.to_csv(
        OUTPUT_PATH / "high_value_transactions.csv",
        index=False
    )

    print("\nAnalytical output files saved successfully.")


# --------------------------------------------------
# 11. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    df = load_transaction_data()

    summary = transaction_summary(df)

    customer_summary = customer_analysis(df)

    type_summary = transaction_type_analysis(df)

    country_summary = geographic_analysis(df)

    daily_summary = daily_transaction_analysis(df)

    threshold, high_value_transactions = (
        high_value_transaction_analysis(df)
    )

    print("\n========== TRANSACTION SUMMARY ==========")

    for metric, value in summary.items():

        if isinstance(value, (int, np.integer)):
            print(f"{metric}: {value:,}")

        else:
            print(f"{metric}: {value:,.2f}")

    print("\n========== TOP 10 CUSTOMERS ==========")

    print(customer_summary.head(10).to_string(index=False))

    print("\n========== TRANSACTION TYPE ANALYSIS ==========")

    print(type_summary.to_string(index=False))

    print("\n========== GEOGRAPHIC ANALYSIS ==========")

    print(country_summary.to_string(index=False))

    print("\n========== HIGH-VALUE TRANSACTIONS ==========")

    print(f"99th percentile threshold: {threshold:,.2f}")

    print(
        f"Transactions above threshold: "
        f"{len(high_value_transactions)}"
    )

    generate_visualisations(
        df,
        customer_summary,
        type_summary,
        country_summary,
        daily_summary
    )

    save_analysis_outputs(
        customer_summary,
        type_summary,
        country_summary,
        daily_summary,
        high_value_transactions
    )

    print("\nEDA COMPLETED SUCCESSFULLY.")
