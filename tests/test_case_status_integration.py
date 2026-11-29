import pandas as pd

from src import case_management as cm


def test_legacy_alert_case_status_is_available_as_status(tmp_path, monkeypatch):
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    case_file = data_dir / "aml_investigation_cases.csv"
    audit_file = data_dir / "investigation_audit_log.csv"

    pd.DataFrame([{
        "case_id": "CASE_LEGACY_001",
        "customer_id": "CUST001",
        "case_status": "Under Review",
        "investigation_outcome": "Pending",
    }]).to_csv(case_file, index=False)

    monkeypatch.setattr(cm, "DATA_DIR", data_dir)
    monkeypatch.setattr(cm, "CASE_FILE", case_file)
    monkeypatch.setattr(cm, "AUDIT_FILE", audit_file)

    cases = cm.load_cases()

    assert cases.loc[0, "status"] == "Under Review"
    assert cases.loc[0, "case_status"] == "Under Review"


def test_new_case_writes_both_status_fields(tmp_path, monkeypatch):
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    monkeypatch.setattr(cm, "DATA_DIR", data_dir)
    monkeypatch.setattr(cm, "CASE_FILE", data_dir / "aml_investigation_cases.csv")
    monkeypatch.setattr(cm, "AUDIT_FILE", data_dir / "investigation_audit_log.csv")

    case_id = cm.create_case(
        customer_id="CUST002",
        alert_type="Structuring",
        priority="High",
        assigned_analyst="Analyst 01",
    )

    cases = cm.load_cases()
    created = cases.loc[cases["case_id"] == case_id].iloc[0]

    assert created["status"] == "Open"
    assert created["case_status"] == "Open"
