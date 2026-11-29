import pandas as pd

from src import alert_investigation as ai


def test_generated_alert_case_has_both_status_columns():
    alerts = pd.DataFrame([{
        "transaction_id": "TX001",
        "customer_id": "CUST001",
        "detection_rule": "High Value Transaction",
        "severity": "High",
        "alert_date": "2026-01-01",
    }])
    transactions = pd.DataFrame([{
        "transaction_id": "TX001",
        "transaction_amount": 25000,
        "country": "India",
        "anomaly_methods_triggered": 2,
    }])
    customer_risk = pd.DataFrame([{
        "customer_id": "CUST001",
        "customer_risk_score": 82,
        "risk_category": "High",
    }])

    cases = ai.create_investigation_cases(alerts, transactions, customer_risk)

    assert cases.loc[0, "case_status"] == "Open"
    assert cases.loc[0, "status"] == "Open"


def test_alert_case_update_keeps_status_aliases_in_sync(tmp_path, monkeypatch):
    case_file = tmp_path / "aml_investigation_cases.csv"
    audit_file = tmp_path / "investigation_audit_log.csv"

    pd.DataFrame([{
        "case_id": "CASE_000001",
        "customer_id": "CUST001",
        "case_status": "Open",
        "status": "Open",
        "investigation_outcome": "Pending",
        "analyst_notes": "",
    }]).to_csv(case_file, index=False)

    monkeypatch.setattr(ai, "CASE_FILE", case_file)
    monkeypatch.setattr(ai, "AUDIT_FILE", audit_file)

    ai.update_case(
        case_id="CASE_000001",
        new_status="Under Review",
        analyst_notes="Initial review completed",
        outcome="Pending",
    )

    saved = pd.read_csv(case_file)
    assert saved.loc[0, "case_status"] == "Under Review"
    assert saved.loc[0, "status"] == "Under Review"
