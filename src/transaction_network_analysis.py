
import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from pathlib import Path
from io import BytesIO


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Transaction Network Analysis",
    page_icon="🔗",
    layout="wide"
)

st.title("Transaction Network Analysis")
st.markdown(
    """
    Analyse relationships between accounts, identify highly connected
    accounts, and detect potential circular transaction patterns.
    """
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_transactions.csv"
)


# ============================================================
# 3. LOAD TRANSACTION DATA
# ============================================================

def load_transaction_data(uploaded_file=None):

    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    return None


# ============================================================
# 4. PREPARE TRANSACTION DATA
# ============================================================

def prepare_transaction_data(
    df,
    sender_column,
    receiver_column,
    amount_column
):

    required_columns = [
        sender_column,
        receiver_column,
        amount_column
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = df.copy()

    data["_source"] = (
        data[sender_column]
        .astype("string")
        .str.strip()
    )

    data["_destination"] = (
        data[receiver_column]
        .astype("string")
        .str.strip()
    )

    data["_amount"] = pd.to_numeric(
        data[amount_column],
        errors="coerce"
    )

    data = data.dropna(
        subset=[
            "_source",
            "_destination",
            "_amount"
        ]
    )

    data = data[
        (data["_source"] != "")
        & (data["_destination"] != "")
        & (data["_amount"] > 0)
    ].copy()

    if data.empty:
        raise ValueError(
            "No valid transactions remain after data cleaning."
        )

    return data


# ============================================================
# 5. BUILD TRANSACTION NETWORK
# ============================================================

def build_transaction_network(df):

    graph = nx.DiGraph()

    for _, row in df.iterrows():

        source = row["_source"]
        destination = row["_destination"]
        amount = float(row["_amount"])

        if graph.has_edge(source, destination):

            graph[source][destination]["weight"] += amount

            graph[source][destination][
                "transaction_count"
            ] += 1

        else:

            graph.add_edge(
                source,
                destination,
                weight=amount,
                transaction_count=1
            )

    return graph


# ============================================================
# 6. CALCULATE ACCOUNT-LEVEL NETWORK METRICS
# ============================================================

def calculate_network_metrics(graph):

    if graph.number_of_nodes() == 0:
        return pd.DataFrame()

    in_degree = dict(graph.in_degree())
    out_degree = dict(graph.out_degree())

    in_centrality = nx.in_degree_centrality(graph)
    out_centrality = nx.out_degree_centrality(graph)

    betweenness = nx.betweenness_centrality(
        graph,
        normalized=True
    )

    records = []

    for account in graph.nodes():

        incoming_value = sum(
            graph[p][account]["weight"]
            for p in graph.predecessors(account)
        )

        outgoing_value = sum(
            graph[account][p]["weight"]
            for p in graph.successors(account)
        )

        total_transactions = (
            in_degree[account]
            + out_degree[account]
        )

        records.append({

            "account_id": account,

            "incoming_connections": in_degree[account],

            "outgoing_connections": out_degree[account],

            "total_connections": (
                in_degree[account]
                + out_degree[account]
            ),

            "incoming_transaction_value": incoming_value,

            "outgoing_transaction_value": outgoing_value,

            "net_transaction_value": (
                incoming_value - outgoing_value
            ),

            "in_degree_centrality": in_centrality[account],

            "out_degree_centrality": out_centrality[account],

            "betweenness_centrality": betweenness[account],

            "total_transaction_connections": total_transactions

        })

    metrics = pd.DataFrame(records)

    metrics = metrics.sort_values(
        by="total_connections",
        ascending=False
    ).reset_index(drop=True)

    return metrics


# ============================================================
# 7. IDENTIFY HIGHLY CONNECTED ACCOUNTS
# ============================================================

def identify_high_connectivity_accounts(
    metrics,
    minimum_connections=4
):

    if metrics.empty:
        return metrics.copy()

    high_connectivity = metrics[
        metrics["total_connections"] >= minimum_connections
    ].copy()

    high_connectivity["network_alert"] = (
        "High Network Connectivity"
    )

    return high_connectivity


# ============================================================
# 8. DETECT CIRCULAR TRANSACTION PATTERNS
# ============================================================

def detect_circular_transactions(
    graph,
    maximum_cycle_length=5,
    maximum_cycles=500
):

    results = []

    if graph.number_of_nodes() == 0:
        return pd.DataFrame(
            columns=[
                "cycle_id",
                "accounts_in_cycle",
                "cycle_length",
                "total_transaction_value",
                "total_transaction_count",
                "potential_circular_activity"
            ]
        )

    # Restrict the graph to a manageable number of nodes.
    # This is a computational safeguard, not a risk threshold.

    if graph.number_of_nodes() > 1000:

        top_nodes = sorted(
            graph.degree(),
            key=lambda item: item[1],
            reverse=True
        )[:1000]

        selected_nodes = [
            node for node, degree in top_nodes
        ]

        search_graph = graph.subgraph(
            selected_nodes
        ).copy()

    else:

        search_graph = graph

    cycle_iterator = nx.simple_cycles(
        search_graph,
        length_bound=maximum_cycle_length
    )

    for cycle_number, cycle in enumerate(
        cycle_iterator,
        start=1
    ):

        if cycle_number > maximum_cycles:
            break

        cycle_edges = []

        for index in range(len(cycle)):

            source = cycle[index]

            destination = cycle[
                (index + 1) % len(cycle)
            ]

            cycle_edges.append(
                (source, destination)
            )

        total_value = sum(
            graph[source][destination]["weight"]
            for source, destination in cycle_edges
        )

        total_count = sum(
            graph[source][destination]["transaction_count"]
            for source, destination in cycle_edges
        )

        results.append({

            "cycle_id": f"CYCLE_{cycle_number:04d}",

            "accounts_in_cycle": " → ".join(
                cycle + [cycle[0]]
            ),

            "cycle_length": len(cycle),

            "total_transaction_value": total_value,

            "total_transaction_count": total_count,

            "potential_circular_activity": True

        })

    return pd.DataFrame(results)


# ============================================================
# 9. CREATE NETWORK VISUALISATION
# ============================================================

def plot_transaction_network(
    graph,
    maximum_nodes=50
):

    if graph.number_of_nodes() == 0:
        return None

    # Select highly connected nodes for readability.

    ranked_nodes = sorted(
        graph.degree(),
        key=lambda item: item[1],
        reverse=True
    )

    selected_nodes = [
        node
        for node, degree in ranked_nodes[:maximum_nodes]
    ]

    visual_graph = graph.subgraph(
        selected_nodes
    ).copy()

    if visual_graph.number_of_nodes() == 0:
        return None

    fig, ax = plt.subplots(figsize=(14, 9))

    positions = nx.spring_layout(
        visual_graph,
        seed=42,
        k=0.8
    )

    nx.draw_networkx_nodes(
        visual_graph,
        positions,
        node_size=900,
        node_color="skyblue",
        edgecolors="black",
        ax=ax
    )

    nx.draw_networkx_labels(
        visual_graph,
        positions,
        font_size=8,
        ax=ax
    )

    nx.draw_networkx_edges(
        visual_graph,
        positions,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=15,
        width=1.5,
        connectionstyle="arc3,rad=0.08",
        ax=ax
    )

    ax.set_title(
        "Transaction Network – Account Relationships",
        fontsize=15
    )

    ax.axis("off")

    fig.tight_layout()

    return fig


# ============================================================
# 10. EXPORT REPORTS TO EXCEL
# ============================================================

def create_excel_report(
    metrics,
    cycles,
    high_connectivity
):

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        metrics.to_excel(
            writer,
            sheet_name="Account Metrics",
            index=False
        )

        cycles.to_excel(
            writer,
            sheet_name="Circular Transactions",
            index=False
        )

        high_connectivity.to_excel(
            writer,
            sheet_name="High Connectivity",
            index=False
        )

    output.seek(0)

    return output.getvalue()


# ============================================================
# 11. STREAMLIT DASHBOARD
# ============================================================

def main():

    st.sidebar.header("Network Analysis Settings")

    uploaded_file = st.sidebar.file_uploader(
        "Upload transaction CSV",
        type=["csv"]
    )

    df = load_transaction_data(
        uploaded_file
    )

    if df is None:

        st.warning(
            "No transaction dataset was found. "
            "Please upload a CSV file to continue."
        )

        st.info(
            "Your dataset must contain sender account, "
            "receiver account and transaction amount columns."
        )

        return

    if df.empty:

        st.error(
            "The uploaded transaction dataset is empty."
        )

        return

    st.subheader("Transaction Dataset")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.caption(
        f"Dataset contains {len(df):,} transaction records."
    )

    # --------------------------------------------------------
    # COLUMN SELECTION
    # --------------------------------------------------------

    st.sidebar.subheader(
        "Map Transaction Columns"
    )

    columns = df.columns.tolist()

    sender_column = st.sidebar.selectbox(
        "Sender Account Column",
        columns
    )

    receiver_column = st.sidebar.selectbox(
        "Receiver Account Column",
        columns,
        index=min(1, len(columns) - 1)
    )

    amount_column = st.sidebar.selectbox(
        "Transaction Amount Column",
        columns,
        index=min(2, len(columns) - 1)
    )

    minimum_connections = st.sidebar.number_input(
        "Minimum connections for network alert",
        min_value=1,
        max_value=100,
        value=4
    )

    maximum_cycle_length = st.sidebar.slider(
        "Maximum cycle length",
        min_value=2,
        max_value=8,
        value=5
    )

    maximum_cycles = st.sidebar.number_input(
        "Maximum cycles to examine",
        min_value=1,
        max_value=5000,
        value=500
    )

    # --------------------------------------------------------
    # RUN ANALYSIS
    # --------------------------------------------------------

    if st.button(
        "Run Transaction Network Analysis",
        type="primary"
    ):

        try:

            with st.spinner(
                "Building transaction network and analysing accounts..."
            ):

                prepared_data = prepare_transaction_data(
                    df,
                    sender_column,
                    receiver_column,
                    amount_column
                )

                graph = build_transaction_network(
                    prepared_data
                )

                metrics = calculate_network_metrics(
                    graph
                )

                high_connectivity = (
                    identify_high_connectivity_accounts(
                        metrics,
                        minimum_connections
                    )
                )

                cycles = detect_circular_transactions(
                    graph,
                    maximum_cycle_length,
                    maximum_cycles
                )

            # Store results for download and display.

            st.session_state[
                "network_metrics"
            ] = metrics

            st.session_state[
                "network_cycles"
            ] = cycles

            st.session_state[
                "network_high_connectivity"
            ] = high_connectivity

            st.session_state[
                "network_graph"
            ] = graph

            st.session_state[
                "network_prepared_data"
            ] = prepared_data

            st.success(
                "Transaction network analysis completed successfully."
            )

        except Exception as error:

            st.error(
                f"Analysis failed: {error}"
            )

    # --------------------------------------------------------
    # DISPLAY ANALYSIS RESULTS
    # --------------------------------------------------------

    if "network_metrics" not in st.session_state:
        return

    metrics = st.session_state[
        "network_metrics"
    ]

    cycles = st.session_state[
        "network_cycles"
    ]

    high_connectivity = st.session_state[
        "network_high_connectivity"
    ]

    graph = st.session_state[
        "network_graph"
    ]

    prepared_data = st.session_state[
        "network_prepared_data"
    ]

    st.divider()

    st.header("Network Analysis Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Accounts",
        f"{graph.number_of_nodes():,}"
    )

    col2.metric(
        "Transaction Relationships",
        f"{graph.number_of_edges():,}"
    )

    col3.metric(
        "Potential Circular Patterns",
        f"{len(cycles):,}"
    )

    col4.metric(
        "Highly Connected Accounts",
        f"{len(high_connectivity):,}"
    )

    # --------------------------------------------------------
    # NETWORK VISUALISATION
    # --------------------------------------------------------

    st.subheader(
        "Account Transaction Network"
    )

    st.caption(
        "The graph displays the most highly connected accounts. "
        "An arrow indicates the direction of money movement."
    )

    figure = plot_transaction_network(
        graph,
        maximum_nodes=50
    )

    if figure is not None:

        st.pyplot(
            figure,
            use_container_width=True
        )

        plt.close(figure)

    # --------------------------------------------------------
    # ACCOUNT METRICS
    # --------------------------------------------------------

    st.subheader(
        "Account-Level Network Metrics"
    )

    st.dataframe(
        metrics,
        use_container_width=True
    )

    # --------------------------------------------------------
    # HIGH CONNECTIVITY
    # --------------------------------------------------------

    st.subheader(
        "Highly Connected Accounts"
    )

    if high_connectivity.empty:

        st.info(
            "No accounts met the selected connection threshold."
        )

    else:

        st.dataframe(
            high_connectivity,
            use_container_width=True
        )

    # --------------------------------------------------------
    # CIRCULAR TRANSACTIONS
    # --------------------------------------------------------

    st.subheader(
        "Potential Circular Transaction Patterns"
    )

    if cycles.empty:

        st.info(
            "No circular transaction patterns were identified "
            "within the selected search limits."
        )

    else:

        st.dataframe(
            cycles,
            use_container_width=True
        )

        st.warning(
            "Circular transaction patterns are investigation leads, "
            "not proof of money laundering."
        )

    # --------------------------------------------------------
    # TRANSACTION RELATIONSHIP SUMMARY
    # --------------------------------------------------------

    st.subheader(
        "Transaction Relationship Summary"
    )

    relationship_summary = (
        prepared_data
        .groupby(
            ["_source", "_destination"],
            as_index=False
        )
        .agg(
            total_transaction_value=("_amount", "sum"),
            transaction_count=("_amount", "count")
        )
        .rename(
            columns={
                "_source": "sender_account",
                "_destination": "receiver_account"
            }
        )
        .sort_values(
            by="total_transaction_value",
            ascending=False
        )
    )

    st.dataframe(
        relationship_summary,
        use_container_width=True
    )

    # --------------------------------------------------------
    # DOWNLOAD REPORTS
    # --------------------------------------------------------

    st.subheader(
        "Download Network Analysis Reports"
    )

    excel_data = create_excel_report(
        metrics,
        cycles,
        high_connectivity
    )

    st.download_button(
        label="Download Complete Excel Report",
        data=excel_data,
        file_name="transaction_network_analysis_report.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        )
    )

    st.download_button(
        label="Download Account Metrics CSV",
        data=metrics.to_csv(index=False),
        file_name="account_network_metrics.csv",
        mime="text/csv"
    )

    st.download_button(
        label="Download Circular Transactions CSV",
        data=cycles.to_csv(index=False),
        file_name="circular_transaction_patterns.csv",
        mime="text/csv"
    )


# ============================================================
# 12. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
