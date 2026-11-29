
import streamlit as st
import pandas as pd

from pathlib import Path
from datetime import datetime
from uuid import uuid4


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AML Case Management",
    page_icon="📁",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"

CASE_FILE = DATA_DIR / "aml_investigation_cases.csv"

AUDIT_FILE = DATA_DIR / "investigation_audit_log.csv"


# ============================================================
# 2. CASE AND AUDIT SCHEMAS
# ============================================================

CASE_COLUMNS = [
    "case_id",
    "customer_id",
    "alert_type",
    "priority",
    "status",
    "case_status",
    "assigned_analyst",
    "investigation_outcome",
    "analyst_notes",
    "created_at",
    "updated_at"
]

AUDIT_COLUMNS = [
    "audit_id",
    "case_id",
    "previous_status",
    "new_status",
    "investigation_outcome",
    "analyst_notes",
    "updated_by",
    "updated_at"
]

VALID_STATUSES = [
    "Open",
    "Under Review",
    "Escalated",
    "Closed"
]

VALID_PRIORITIES = [
    "High",
    "Medium",
    "Low"
]

VALID_OUTCOMES = [
    "Pending",
    "Further Investigation Required",
    "Suspicious Activity Identified",
    "No Suspicious Activity Identified"
]


# ============================================================
# 3. DIRECTORY AND FILE INITIALISATION
# ============================================================

def initialise_storage():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not CASE_FILE.exists():

        pd.DataFrame(
            columns=CASE_COLUMNS
        ).to_csv(
            CASE_FILE,
            index=False
        )

    if not AUDIT_FILE.exists():

        pd.DataFrame(
            columns=AUDIT_COLUMNS
        ).to_csv(
            AUDIT_FILE,
            index=False
        )


# ============================================================
# 4. LOAD CASE REGISTER
# ============================================================

def load_cases():

    initialise_storage()

    cases = pd.read_csv(
        CASE_FILE,
        dtype=str,
        keep_default_na=False
    )

    # Preserve existing columns and add missing fields.

    for column in CASE_COLUMNS:

        if column not in cases.columns:

            cases[column] = ""

    # Keep the alert-investigation and case-management status fields aligned.
    cases["status"] = cases["status"].where(
        cases["status"].ne(""),
        cases["case_status"]
    )
    cases["case_status"] = cases["case_status"].where(
        cases["case_status"].ne(""),
        cases["status"]
    )

    return cases


# ============================================================
# 5. LOAD AUDIT LOG
# ============================================================

def load_audit_log():

    initialise_storage()

    audit = pd.read_csv(
        AUDIT_FILE,
        dtype=str,
        keep_default_na=False
    )

    for column in AUDIT_COLUMNS:

        if column not in audit.columns:

            audit[column] = ""

    return audit


# ============================================================
# 6. SAVE CASE REGISTER
# ============================================================

def save_cases(cases):

    initialise_storage()

    # Preserve any additional columns from an older register.

    cases.to_csv(
        CASE_FILE,
        index=False
    )


# ============================================================
# 7. RECORD AUDIT ACTIVITY
# ============================================================

def record_audit(
    case_id,
    previous_status,
    new_status,
    outcome,
    notes,
    updated_by
):

    audit = load_audit_log()

    new_entry = {

        "audit_id": f"AUDIT_{uuid4().hex[:12].upper()}",

        "case_id": str(case_id),

        "previous_status": str(previous_status),

        "new_status": str(new_status),

        "investigation_outcome": str(outcome),

        "analyst_notes": str(notes),

        "updated_by": str(updated_by),

        "updated_at": datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

    }

    audit = pd.concat(
        [
            audit,
            pd.DataFrame([new_entry])
        ],
        ignore_index=True
    )

    audit.to_csv(
        AUDIT_FILE,
        index=False
    )


# ============================================================
# 8. GENERATE UNIQUE CASE ID
# ============================================================

def generate_case_id():

    cases = load_cases()

    existing_ids = set(
        cases["case_id"].astype(str)
    )

    while True:

        case_id = (
            "CASE_"
            + datetime.now().strftime("%Y%m%d")
            + "_"
            + uuid4().hex[:6].upper()
        )

        if case_id not in existing_ids:

            return case_id


# ============================================================
# 9. CREATE INVESTIGATION CASE
# ============================================================

def create_case(
    customer_id,
    alert_type,
    priority,
    assigned_analyst,
    analyst_notes=""
):

    if not str(customer_id).strip():

        raise ValueError(
            "Customer ID cannot be empty."
        )

    if not str(alert_type).strip():

        raise ValueError(
            "Alert type cannot be empty."
        )

    if priority not in VALID_PRIORITIES:

        raise ValueError(
            "Invalid case priority."
        )

    if not str(assigned_analyst).strip():

        raise ValueError(
            "Assigned analyst cannot be empty."
        )

    cases = load_cases()

    case_id = generate_case_id()

    timestamp = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    new_case = {

        "case_id": case_id,

        "customer_id": str(customer_id).strip(),

        "alert_type": str(alert_type).strip(),

        "priority": priority,

        "status": "Open",

        "case_status": "Open",

        "assigned_analyst": str(
            assigned_analyst
        ).strip(),

        "investigation_outcome": "Pending",

        "analyst_notes": str(
            analyst_notes
        ).strip(),

        "created_at": timestamp,

        "updated_at": timestamp

    }

    cases = pd.concat(
        [
            cases,
            pd.DataFrame([new_case])
        ],
        ignore_index=True
    )

    save_cases(cases)

    record_audit(
        case_id=case_id,
        previous_status="",
        new_status="Open",
        outcome="Pending",
        notes=analyst_notes,
        updated_by=assigned_analyst
    )

    return case_id


# ============================================================
# 10. UPDATE EXISTING CASE
# ============================================================

def update_case(
    case_id,
    new_status,
    analyst_notes,
    updated_by,
    outcome="Pending",
    assigned_analyst=None,
    priority=None
):

    if new_status not in VALID_STATUSES:

        raise ValueError(
            "Invalid investigation status."
        )

    if outcome not in VALID_OUTCOMES:

        raise ValueError(
            "Invalid investigation outcome."
        )

    if priority is not None:

        if priority not in VALID_PRIORITIES:

            raise ValueError(
                "Invalid case priority."
            )

    if not str(updated_by).strip():

        raise ValueError(
            "Please provide the analyst name."
        )

    cases = load_cases()

    matching_rows = cases.index[
        cases["case_id"].astype(str) == str(case_id)
    ].tolist()

    if not matching_rows:

        raise ValueError(
            f"Case ID {case_id} was not found."
        )

    index = matching_rows[0]

    # Explicit string conversion avoids pandas
    # incompatible dtype assignment errors.

    cases = cases.astype(str)

    previous_status = cases.at[
        index,
        "status"
    ]

    cases.at[
        index,
        "status"
    ] = str(new_status)

    cases.at[
        index,
        "case_status"
    ] = str(new_status)

    cases.at[
        index,
        "investigation_outcome"
    ] = str(outcome)

    cases.at[
        index,
        "analyst_notes"
    ] = str(analyst_notes)

    if assigned_analyst is not None:

        cases.at[
            index,
            "assigned_analyst"
        ] = str(assigned_analyst)

    if priority is not None:

        cases.at[
            index,
            "priority"
        ] = str(priority)

    timestamp = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    cases.at[
        index,
        "updated_at"
    ] = timestamp

    save_cases(cases)

    record_audit(
        case_id=case_id,
        previous_status=previous_status,
        new_status=new_status,
        outcome=outcome,
        notes=analyst_notes,
        updated_by=updated_by
    )

    return True


# ============================================================
# 11. GET CASE DETAILS
# ============================================================

def get_case_details(case_id):

    cases = load_cases()

    matching_cases = cases[
        cases["case_id"].astype(str) == str(case_id)
    ]

    if matching_cases.empty:

        return None

    return matching_cases.iloc[0].to_dict()


# ============================================================
# 12. GET CASE AUDIT HISTORY
# ============================================================

def get_case_history(case_id):

    audit = load_audit_log()

    history = audit[
        audit["case_id"].astype(str) == str(case_id)
    ].copy()

    if "updated_at" in history.columns:

        history = history.sort_values(
            "updated_at",
            ascending=False
        )

    return history


# ============================================================
# 13. GENERATE CASE SUMMARY
# ============================================================

def generate_case_summary(cases):

    if cases.empty:

        return {
            "total": 0,
            "open": 0,
            "under_review": 0,
            "escalated": 0,
            "closed": 0
        }

    statuses = cases["status"].astype(str)

    return {

        "total": len(cases),

        "open": int(
            (statuses == "Open").sum()
        ),

        "under_review": int(
            (statuses == "Under Review").sum()
        ),

        "escalated": int(
            (statuses == "Escalated").sum()
        ),

        "closed": int(
            (statuses == "Closed").sum()
        )

    }


# ============================================================
# 14. STREAMLIT DASHBOARD
# ============================================================

def main():

    initialise_storage()

    st.title(
        "AML Case Management & Investigation"
    )

    st.markdown(
        """
        Manage financial crime investigation cases,
        document analyst findings and maintain an
        investigation audit trail.
        """
    )

    cases = load_cases()

    # --------------------------------------------------------
    # CASE OVERVIEW
    # --------------------------------------------------------

    st.header("Investigation Overview")

    summary = generate_case_summary(cases)

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Total Cases",
        summary["total"]
    )

    col2.metric(
        "Open",
        summary["open"]
    )

    col3.metric(
        "Under Review",
        summary["under_review"]
    )

    col4.metric(
        "Escalated",
        summary["escalated"]
    )

    col5.metric(
        "Closed",
        summary["closed"]
    )

    st.divider()

    # --------------------------------------------------------
    # CREATE NEW CASE
    # --------------------------------------------------------

    st.header("Create Investigation Case")

    with st.form("create_case_form"):

        col1, col2 = st.columns(2)

        with col1:

            customer_id = st.text_input(
                "Customer ID"
            )

            alert_type = st.selectbox(
                "Alert Type",
                [
                    "Unusual Transaction Frequency",
                    "Structuring / Smurfing",
                    "Geographical Risk",
                    "Unusual Customer Behaviour",
                    "Suspicious Transaction Pattern",
                    "Transaction Network Alert",
                    "Other"
                ]
            )

            priority = st.selectbox(
                "Investigation Priority",
                VALID_PRIORITIES
            )

        with col2:

            assigned_analyst = st.text_input(
                "Assigned Analyst"
            )

            initial_notes = st.text_area(
                "Initial Investigation Notes"
            )

        submitted = st.form_submit_button(
            "Create Investigation Case",
            type="primary"
        )

        if submitted:

            try:

                case_id = create_case(
                    customer_id=customer_id,
                    alert_type=alert_type,
                    priority=priority,
                    assigned_analyst=assigned_analyst,
                    analyst_notes=initial_notes
                )

                st.success(
                    f"Investigation case created successfully: {case_id}"
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Unable to create case: {error}"
                )

    st.divider()

    # --------------------------------------------------------
    # VIEW CASE REGISTER
    # --------------------------------------------------------

    st.header("Investigation Case Register")

    cases = load_cases()

    if cases.empty:

        st.info(
            "No investigation cases are currently available."
        )

    else:

        priority_filter = st.selectbox(
            "Filter by Priority",
            [
                "All",
                "High",
                "Medium",
                "Low"
            ],
            key="priority_filter"
        )

        status_filter = st.selectbox(
            "Filter by Status",
            [
                "All",
                *VALID_STATUSES
            ],
            key="status_filter"
        )

        filtered_cases = cases.copy()

        if priority_filter != "All":

            filtered_cases = filtered_cases[
                filtered_cases["priority"] == priority_filter
            ]

        if status_filter != "All":

            filtered_cases = filtered_cases[
                filtered_cases["status"] == status_filter
            ]

        st.dataframe(
            filtered_cases,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Case Register",
            data=filtered_cases.to_csv(
                index=False
            ),
            file_name="aml_investigation_cases.csv",
            mime="text/csv"
        )

    st.divider()

    # --------------------------------------------------------
    # UPDATE CASE
    # --------------------------------------------------------

    st.header("Update Investigation Case")

    cases = load_cases()

    if not cases.empty:

        available_cases = cases["case_id"].tolist()

        with st.form("update_case_form"):

            selected_case = st.selectbox(
                "Select Case ID",
                available_cases
            )

            case_details = get_case_details(
                selected_case
            )

            if case_details:

                st.caption(
                    f"Customer: {case_details['customer_id']}"
                )

                st.caption(
                    f"Alert: {case_details['alert_type']}"
                )

                st.caption(
                    f"Current status: {case_details['status']}"
                )

            col1, col2 = st.columns(2)

            with col1:

                new_status = st.selectbox(
                    "New Investigation Status",
                    VALID_STATUSES
                )

                new_outcome = st.selectbox(
                    "Investigation Outcome",
                    VALID_OUTCOMES
                )

                new_priority = st.selectbox(
                    "Updated Priority",
                    VALID_PRIORITIES,
                    index=(
                        VALID_PRIORITIES.index(
                            case_details["priority"]
                        )
                        if case_details
                        and case_details["priority"] in VALID_PRIORITIES
                        else 1
                    )
                )

            with col2:

                updated_by = st.text_input(
                    "Analyst Updating Case"
                )

                updated_analyst = st.text_input(
                    "Assigned Analyst",
                    value=(
                        case_details["assigned_analyst"]
                        if case_details
                        else ""
                    )
                )

                investigation_notes = st.text_area(
                    "Investigation Findings / Notes"
                )

            update_submitted = st.form_submit_button(
                "Update Investigation Case"
            )

            if update_submitted:

                try:

                    update_case(
                        case_id=selected_case,
                        new_status=new_status,
                        analyst_notes=investigation_notes,
                        updated_by=updated_by,
                        outcome=new_outcome,
                        assigned_analyst=updated_analyst,
                        priority=new_priority
                    )

                    st.success(
                        f"Case {selected_case} updated successfully."
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Unable to update case: {error}"
                    )

    else:

        st.info(
            "Create an investigation case before updating it."
        )

    st.divider()

    # --------------------------------------------------------
    # CASE INVESTIGATION HISTORY
    # --------------------------------------------------------

    st.header("Investigation Audit Trail")

    cases = load_cases()

    if not cases.empty:

        history_case_id = st.selectbox(
            "Select Case to View Investigation History",
            cases["case_id"].tolist(),
            key="history_case"
        )

        history = get_case_history(
            history_case_id
        )

        if history.empty:

            st.info(
                "No audit history is available for this case."
            )

        else:

            st.dataframe(
                history,
                use_container_width=True,
                hide_index=True
            )

        st.download_button(
            "Download Case Audit History",
            data=history.to_csv(
                index=False
            ),
            file_name=f"{history_case_id}_audit_history.csv",
            mime="text/csv"
        )

    # --------------------------------------------------------
    # COMPLETE AUDIT LOG
    # --------------------------------------------------------

    with st.expander(
        "View Complete Investigation Audit Log"
    ):

        audit = load_audit_log()

        st.dataframe(
            audit,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Complete Audit Log",
            data=audit.to_csv(
                index=False
            ),
            file_name="investigation_audit_log.csv",
            mime="text/csv"
        )


# ============================================================
# 15. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
