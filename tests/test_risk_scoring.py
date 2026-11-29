
import pandas as pd
import pytest

from src.risk_scoring_engine import (
    RISK_WEIGHTS,
    validate_risk_data,
    calculate_risk_score,
    assign_risk_category,
    classify_customers,
    identify_dominant_risk_factor,
    generate_risk_report
)


@pytest.fixture
def sample_risk_data():

    return pd.DataFrame({
        "customer_id": ["CUST001", "CUST002"],
        "frequency_risk": [20, 90],
        "structuring_risk": [10, 90],
        "geographical_risk": [15, 80],
        "behavioural_risk": [20, 85],
        "suspicious_pattern_risk": [10, 95],
        "network_risk": [15, 90]
    })


def test_risk_weights_total_100_percent():

    assert sum(RISK_WEIGHTS.values()) == pytest.approx(1.0)


def test_validate_risk_data(sample_risk_data):

    result = validate_risk_data(
        sample_risk_data,
        "customer_id"
    )

    assert len(result) == 2
    assert "customer_id" in result.columns


def test_invalid_risk_score_raises_error(sample_risk_data):

    sample_risk_data.loc[0, "frequency_risk"] = 150

    with pytest.raises(ValueError):

        validate_risk_data(
            sample_risk_data,
            "customer_id"
        )


def test_duplicate_customer_ids_raise_error(sample_risk_data):

    sample_risk_data.loc[1, "customer_id"] = "CUST001"

    with pytest.raises(ValueError):

        validate_risk_data(
            sample_risk_data,
            "customer_id"
        )


def test_risk_category_classification():

    assert assign_risk_category(20) == "Low"

    assert assign_risk_category(45) == "Medium"

    assert assign_risk_category(85) == "High"


def test_calculate_risk_score(sample_risk_data):

    result = calculate_risk_score(
        sample_risk_data,
        "customer_id"
    )

    assert "risk_score" in result.columns

    assert result["risk_score"].between(0, 100).all()

    assert result.loc[1, "risk_score"] > result.loc[0, "risk_score"]


def test_customer_classification(sample_risk_data):

    scored = calculate_risk_score(
        sample_risk_data,
        "customer_id"
    )

    result = classify_customers(scored)

    assert "risk_category" in result.columns

    assert result.loc[0, "risk_category"] == "Low"

    assert result.loc[1, "risk_category"] == "High"


def test_dominant_risk_factor(sample_risk_data):

    scored = calculate_risk_score(
        sample_risk_data,
        "customer_id"
    )

    result = identify_dominant_risk_factor(scored)

    assert "dominant_risk_factor" in result.columns

    assert result["dominant_risk_factor"].notna().all()


def test_generate_final_risk_report(sample_risk_data):

    result = generate_risk_report(
        sample_risk_data,
        "customer_id"
    )

    assert len(result) == 2

    assert "risk_rank" in result.columns

    assert "risk_score" in result.columns

    assert "risk_category" in result.columns

    assert result["risk_score"].is_monotonic_decreasing
