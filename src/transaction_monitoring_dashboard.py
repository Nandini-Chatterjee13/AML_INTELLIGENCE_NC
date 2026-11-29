import streamlit as st
import pandas as pd
import os


# --------------------------------------------------
# 1. LOAD TRANSACTION DATA
# --------------------------------------------------

def load_transaction_data():

    file_path = os.path.join(
        "data",
        "processed",
        "processed_transactions.csv"
    )

    if not os.path.exists(file_path):
        st.error("Transaction dataset not found.")
        return None

    try:
        df = pd.read_csv(file_path)

        if df.empty:
            st.warning("Transaction dataset is empty.")
            return None

        return df

    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None


# --------------------------------------------------
# 2. TRANSACTION MONITORING DASHBOARD
# --------------------------------------------------

def render_transaction_monitoring():

    st.title("Transaction Monitoring")

    st.write(
        "Monitor financial transactions and identify "
        "potentially unusual transaction patterns."
    )

    st.divider()

    df = load_transaction_data()

    if df is None:
        return

    # --------------------------------------------------
    # 3. DATASET OVERVIEW
    # --------------------------------------------------

    st.subheader("Transaction Dataset Overview")

    total_transactions = len(df)

    total_columns = len(df.columns)

    duplicate_records = int(df.duplicated().sum())

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

    col2.metric(
        "Total Variables",
        total_columns
    )

    col3.metric(
        "Duplicate Records",
        f"{duplicate_records:,}"
    )

    st.divider()

    # --------------------------------------------------
    # 4. TRANSACTION RECORDS
    # --------------------------------------------------

    st.subheader("Transaction Records")

    search_query = st.text_input(
        "Search transaction records",
        placeholder="Enter customer ID or transaction ID"
    )

    filtered_df = df.copy()

    if search_query:

        mask = filtered_df.astype(str).apply(
            lambda column: column.str.contains(
                search_query,
                case=False,
                na=False
            )
        ).any(axis=1)

        filtered_df = filtered_df[mask]

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Displaying {len(filtered_df):,} "
        f"of {total_transactions:,} transactions."
    )

    # --------------------------------------------------
    # 5. HIGH-VALUE TRANSACTION DETECTION
    # --------------------------------------------------

    st.divider()

    st.header("High-Value Transaction Detection")

    st.write(
        "Identify transactions exceeding a user-defined "
        "monetary threshold."
    )

    # Identify numeric columns

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:

        st.warning(
            "No numeric columns were identified. "
            "Please inspect your transaction dataset."
        )

    else:

        amount_column = st.selectbox(
            "Select transaction amount column",
            options=numeric_columns
        )

        amounts = pd.to_numeric(
            df[amount_column],
            errors="coerce"
        )

        valid_amounts = amounts.dropna()

        if valid_amounts.empty:

            st.warning(
                "The selected column contains no valid "
                "numeric transaction amounts."
            )

        elif (valid_amounts < 0).any():

            st.warning(
                "Negative values exist in this column. "
                "Verify whether these represent reversals, "
                "refunds or data-quality issues before screening."
            )

            # Continue with non-negative transaction amounts
            valid_amounts = valid_amounts[valid_amounts >= 0]

        if not valid_amounts.empty:

            # Default threshold: 95th percentile

            default_threshold = float(
                valid_amounts.quantile(0.95)
            )

            maximum_amount = float(valid_amounts.max())

            minimum_amount = float(valid_amounts.min())

            if maximum_amount == minimum_amount:

                st.info(
                    "All valid transaction amounts are identical. "
                    "A meaningful value threshold cannot be established."
                )

            else:

                threshold = st.number_input(
                    "Enter high-value transaction threshold",
                    min_value=minimum_amount,
                    max_value=maximum_amount,
                    value=min(
                        max(default_threshold, minimum_amount),
                        maximum_amount
                    ),
                    step=1000.0,
                    format="%.2f"
                )

                # Create monitoring dataset

                monitoring_df = df.copy()

                monitoring_df["Transaction_Amount"] = amounts

                monitoring_df["Monitoring_Status"] = "Normal"

                monitoring_df.loc[
                    amounts > threshold,
                    "Monitoring_Status"
                ] = "High Value - Review"

                high_value_df = monitoring_df[
                    monitoring_df["Monitoring_Status"]
                    == "High Value - Review"
                ]

                # Calculate KPIs

                valid_count = len(valid_amounts)

                high_value_count = len(high_value_df)

                high_value_percentage = (
                    high_value_count / valid_count
                ) * 100

                # Display results

                st.subheader("Monitoring Results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "High-Value Transactions",
                    f"{high_value_count:,}"
                )

                col2.metric(
                    "High-Value Transaction %",
                    f"{high_value_percentage:.2f}%"
                )

                col3.metric(
                    "Selected Threshold",
                    f"{threshold:,.2f}"
                )

                st.divider()

                # Display flagged transactions

                st.subheader(
                    "Transactions Flagged for Review"
                )

                if not high_value_df.empty:

                    st.dataframe(
                        high_value_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = high_value_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Flagged Transactions",
                        data=csv_data,
                        file_name="high_value_transactions.csv",
                        mime="text/csv"
                    )

                else:

                    st.success(
                        "No transactions exceeded the selected threshold."
                    )

    # --------------------------------------------------
    # 6. DATA QUALITY ASSESSMENT
    # --------------------------------------------------

    st.divider()

    st.header("Data Quality Assessment")

    missing_values = df.isnull().sum()

    quality_df = pd.DataFrame({

        "Column": df.columns,

        "Missing Values": missing_values.values,

        "Missing Percentage": (
            missing_values.values / len(df) * 100
        ).round(2)

    })

    st.dataframe(
        quality_df,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# 7. RUN DASHBOARD
# --------------------------------------------------

if __name__ == "__main__":

    render_transaction_monitoring()
