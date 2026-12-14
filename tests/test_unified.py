import math
import pytest

from fastapi.testclient import TestClient
from backend.main import app
from backend.unified import (
    load_config,
    calculate_score,
    make_unified_decision
)

client = TestClient(app)

EXPECTED_MODELS = {
    "logistic",
    "lightgbm",
    "isolation_forest",
    "minibatch_kmeans",
    "transformer",
    "random_forest"
}


# Verify unified configuration
def test_unified_configuration():

    config = load_config()

    assert set(config["models"]) == EXPECTED_MODELS

    assert 0 <= config["verify_at"] < config["deny_at"] <= 1


# Verify decision boundaries
@pytest.mark.parametrize(
    "decision",
    ["APPROVE", "VERIFY", "DENY"]
)
def test_unified_decisions(decision):

    config = load_config()

    scores = {
        "APPROVE": config["verify_at"] - 0.000001,
        "VERIFY": config["verify_at"],
        "DENY": config["deny_at"]
    }

    assert make_unified_decision(
        scores[decision], config
    ) == decision


# Verify combined scoring
def test_unified_score():

    config = load_config()

    scores = {
        name: 0.0
        for name in config["models"]
    }

    score = calculate_score(scores, config)

    assert score == 0.0


# Verify real transaction predictions
@pytest.mark.parametrize(
    "transaction_id, expected_decision",
    [
        (22761941, "APPROVE"),
        (22877572, "DENY"),
        (23700326, "APPROVE")
    ]
)
def test_unified_prediction(
    transaction_id, expected_decision
):

    response = client.post(
        f"/predict-unified/{transaction_id}"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["transaction_id"] == transaction_id

    assert result["total_models"] == 6

    assert set(result["models"]) == EXPECTED_MODELS

    assert result["decision"] == expected_decision

    assert 0 <= result["risk_score"] <= 1

    for model in result["models"].values():

        assert math.isfinite(model["score"])

        assert model["is_suspicious"] == (
            model["score"] >= model["threshold"]
        )

    assert result["suspicious_votes"] == sum(
        model["is_suspicious"]
        for model in result["models"].values()
    )


# Verify invalid transaction handling
def test_unified_unknown_transaction():

    response = client.post("/predict-unified/-1")

    assert response.status_code == 404