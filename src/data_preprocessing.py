import pandas as pd
import numpy as np
from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"


# --------------------------------------------------
# 2. GENERATE SYNTHETIC TRANSACTION DATA
# --------------------------------------------------


def generate_transaction_data(number_of_transactions=1000):

    np.random.seed(42)

    transaction_types = [
        "Transfer",
        "Cash Deposit",
        "Cash Withdrawal",
        "Online Payment"
    ]

    countries = [
        "India",
        "Singapore",
        "United Kingdom",
        "UAE",
        "United States"
    ]

    customer_ids = [
        f"CUST_{i:04d}" for i in range(1, 101)
    ]

    # Create a common pool of accounts.
    # An account can be a sender in one transaction
    # and a receiver in another transaction.

    account_ids = [
        f"ACC_{i:05d}" for i in range(1, 501)
    ]

    # Associate each customer with a primary account.

    customer_accounts = {
        customer: account_ids[index]
        for index, customer in enumerate(customer_ids)
    }

    selected_customers = np.random.choice(
        customer_ids,
        number_of_transactions
    )

    sender_accounts = [
        customer_accounts[customer]
        for customer in selected_customers
    ]

    receiver_accounts = np.random.choice(
        list(customer_accounts.values()),
        number_of_transactions
    )

    # Avoid self-transfers in the generated base data.

    for index in range(number_of_transactions):
        while receiver_accounts[index] == sender_accounts[index]:
            receiver_accounts[index] = np.random.choice(account_ids)

    transaction_data = {

        "transaction_id": [
            f"TXN_{i:06d}"
            for i in range(1, number_of_transactions + 1)
        ],

        "customer_id": selected_customers,

        "sender_account": sender_accounts,

        "receiver_account": receiver_accounts,

        "transaction_amount": np.random.lognormal(
            mean=8,
            sigma=1,
            size=number_of_transactions
        ).round(2),

        "transaction_type": np.random.choice(
            transaction_types,
            number_of_transactions
        ),

        "transaction_date": pd.to_datetime(
            np.random.choice(
                pd.date_range(
                    start="2026-01-01",
                    end="2026-06-30",
                    freq="h"
                ),
                number_of_transactions
            )
        ),

        "country": np.random.choice(
            countries,
            number_of_transactions
        )
    }

    df = pd.DataFrame(transaction_data)

    return df



# --------------------------------------------------
# 3. DATA VALIDATION
# --------------------------------------------------

def validate_transaction_data(df):

    required_columns = [
        "transaction_id",
        "customer_id",
        "sender_account",
        "receiver_account",
        "transaction_amount",
        "transaction_type",
        "transaction_date",
        "country"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df["transaction_id"].isna().any():
        raise ValueError("Transaction IDs cannot be missing.")

    if df["transaction_id"].duplicated().any():
        raise ValueError("Duplicate transaction IDs detected.")

    if df["transaction_amount"].isna().any():
        raise ValueError("Transaction amounts cannot be missing.")

    if (df["transaction_amount"] < 0).any():
        raise ValueError("Negative transaction amounts detected.")

    return True


# --------------------------------------------------
# 4. DATA PREPROCESSING
# --------------------------------------------------

def preprocess_transaction_data(df):

    df = df.copy()

    validate_transaction_data(df)

    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"],
        errors="coerce"
    )

    if df["transaction_date"].isna().any():
        raise ValueError("Invalid transaction dates detected.")

    df["transaction_type"] = (
        df["transaction_type"].astype(str).str.strip()
    )

    df["country"] = (
        df["country"].astype(str).str.strip()
    )

    df["transaction_amount"] = pd.to_numeric(
        df["transaction_amount"],
        errors="coerce"
    )

    if df["transaction_amount"].isna().any():
        raise ValueError("Invalid transaction amounts detected.")

    df = df.drop_duplicates(
        subset=["transaction_id"]
    )

    df = df.sort_values(
        by="transaction_date"
    ).reset_index(drop=True)

    return df


# --------------------------------------------------
# 5. SAVE PROCESSED DATA
# --------------------------------------------------

def save_transaction_data(df):

    PROCESSED_DATA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        PROCESSED_DATA_PATH / "processed_transactions.csv"
    )

    df.to_csv(output_file, index=False)

    return output_file


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    transactions = generate_transaction_data()

    cleaned_transactions = preprocess_transaction_data(
        transactions
    )

    saved_file = save_transaction_data(
        cleaned_transactions
    )

    print("Transaction data generated successfully.")

    print(
        f"Total transactions: {len(cleaned_transactions)}"
    )

    print(f"Saved file: {saved_file}")

    print("\nSample transaction records:")

    print(cleaned_transactions.head())
