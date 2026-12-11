"""Both decision systems served side by side (needs data/splits and src/models)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import advanced
from backend.main import app

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "splits" / "test.parquet").exists()
    or not (ROOT / "src" / "models" / "ensemble.joblib").exists(),
    reason="Needs data/splits/test.parquet and src/models (run prepare_data.py and train)",
)

client = TestClient(app)


def test_predict_by_id_runs_both_systems():
    fraud_id = advanced.random_test_id(fraud=True, seed=0)
    response = client.post("/predict-by-id", json={"transaction_id": fraud_id})
    assert response.status_code == 200
    body = response.json()

    assert body["hybrid"]["decision"] in {"APPROVE", "VERIFY", "DENY"}
    assert body["ensemble"]["decision"] in {"APPROVE", "VERIFY", "DENY"}
    assert set(body["ensemble"]["models"]) >= {"ensemble", "transformer", "logistic", "lightgbm"}
    assert body["transaction"]["is_fraud"] == 1


def test_unknown_id_is_404():
    response = client.post("/predict-advanced", json={"transaction_id": 1})
    assert response.status_code == 404


@pytest.mark.skipif(
    not (ROOT / "src" / "predictions" / "ensemble_test.parquet").exists(),
    reason="Needs src/predictions (written when the models are scored)",
)
def test_live_scores_match_saved_predictions():
    """The website runs the models live; scores must equal the saved test predictions."""
    import numpy as np
    import pandas as pd

    state = advanced._load()
    ids = state["test"].index[:200]
    probs = advanced.score_rows(state["test"].loc[ids, state["columns"]], state)
    for model in ["ensemble", "transformer", "logistic", "lightgbm"]:
        saved = pd.read_parquet(ROOT / "src" / "predictions" / f"{model}_test.parquet")
        expected = saved.set_index("id").loc[ids, "fraud_prob"].to_numpy()
        assert np.allclose(probs[model], expected, atol=1e-6), model
