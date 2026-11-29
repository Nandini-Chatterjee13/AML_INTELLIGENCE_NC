
import pandas as pd
import pytest

from src import case_management as cm


@pytest.fixture
def temporary_storage(tmp_path, monkeypatch):

    data_dir = tmp_path / "processed"

    data_dir.mkdir()

    case_file = data_dir / "aml_investigation_cases.csv"

    audit_file = data_dir / "investigation_audit_log.csv"

    monkeypatch.setattr(cm, "DATA_DIR", data_dir)

    monkeypatch.setattr(cm, "CASE_FILE", case_file)

    monkeypatch.setattr(cm, "AUDIT_FILE", audit_file)

    cm.initialise_storage()

    return data_dir


def test_initialise_storage(temporary_storage):

    assert cm.CASE_FILE.exists()

    assert cm.AUDIT_FILE.exists()


def test_create_case(temporary_storage):

    case_id = cm.create_case(
        customer_id="CUST001",
        alert_type="Structuring / Smurfing",
        priority="High",
        assigned_analyst="Analyst 01",
        analyst_notes="Initial review required"
    )

    cases = cm.load_cases()

    assert len(cases) == 1

    assert cases.iloc[0]["case_id"] == case_id

    assert cases.iloc[0]["status"] == "Open"


def test_update_case(temporary_storage):

    case_id = cm.create_case(
        customer_id="CUST002",
        alert_type="Unusual Transaction Frequency",
        priority="High",
        assigned_analyst="Analyst 02"
    )

    result = cm.update_case(
        case_id=case_id,
        new_status="Under Review",
        analyst_notes="Reviewing transaction history",
        updated_by="Analyst 02",
        outcome="Further Investigation Required"
    )

    cases = cm.load_cases()

    assert result is True

    assert cases.iloc[0]["status"] == "Under Review"

    assert cases.iloc[0]["investigation_outcome"] == (
        "Further Investigation Required"
    )


def test_audit_log_records_updates(temporary_storage):

    case_id = cm.create_case(
        customer_id="CUST003",
        alert_type="Geographical Risk",
        priority="Medium",
        assigned_analyst="Analyst 03"
    )

    cm.update_case(
        case_id=case_id,
        new_status="Escalated",
        analyst_notes="Requires additional review",
        updated_by="Analyst 03",
        outcome="Further Investigation Required"
    )

    audit = cm.load_audit_log()

    case_history = audit[
        audit["case_id"] == case_id
    ]

    assert len(case_history) == 2

    assert "Escalated" in case_history["new_status"].values


def test_invalid_status_raises_error(temporary_storage):

    case_id = cm.create_case(
        customer_id="CUST004",
        alert_type="Other",
        priority="Low",
        assigned_analyst="Analyst 04"
    )

    with pytest.raises(ValueError):

        cm.update_case(
            case_id=case_id,
            new_status="Invalid Status",
            analyst_notes="Testing invalid status",
            updated_by="Analyst 04"
        )


def test_nonexistent_case_raises_error(temporary_storage):

    with pytest.raises(ValueError):

        cm.update_case(
            case_id="CASE_DOES_NOT_EXIST",
            new_status="Under Review",
            analyst_notes="Testing",
            updated_by="Analyst 01"
        )
