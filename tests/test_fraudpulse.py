import numpy as np
from fastapi.testclient import TestClient
from app.main import create_app
from app.ml_service import FraudMLService


def test_01_model_achieves_strong_pr_auc_on_imbalanced_data():
    svc = FraudMLService()
    card = svc.get_model_card()
    assert card["pr_auc"] >= 0.85
    assert card["roc_auc"] >= 0.95


def test_02_high_risk_transaction_is_flagged():
    svc = FraudMLService()
    res = svc.predict_and_explain({"amount_usd": 950.0, "tx_velocity_1h": 9.0, "distance_km": 320.0, "account_age_days": 5.0, "is_foreign": 1})
    assert res["decision"] == "FLAG_FRAUD"
    assert res["fraud_probability"] > svc.best_threshold


def test_03_low_risk_transaction_is_approved():
    svc = FraudMLService()
    res = svc.predict_and_explain({"amount_usd": 35.0, "tx_velocity_1h": 1.0, "distance_km": 4.0, "account_age_days": 800.0, "is_foreign": 0})
    assert res["decision"] == "APPROVE"


def test_04_prediction_includes_top_3_explainability_reasons():
    svc = FraudMLService()
    res = svc.predict_and_explain({"amount_usd": 500.0, "tx_velocity_1h": 5.0, "distance_km": 100.0, "account_age_days": 20.0, "is_foreign": 1})
    assert len(res["top_reasons"]) == 3


def test_05_drift_detector_flags_critical_shift():
    svc = FraudMLService()
    shifted = list(np.random.default_rng(1).uniform(500, 1500, size=200))
    d = svc.check_drift(shifted)
    assert d["drift_status"] == "CRITICAL_DRIFT"
    assert d["psi"] >= 0.20


def test_06_drift_detector_marks_training_sample_stable():
    svc = FraudMLService()
    sample = [float(x) for x in svc.X_train[:300, 0]]
    d = svc.check_drift(sample)
    assert d["drift_status"] == "STABLE"


def test_07_api_model_card_endpoint():
    c = TestClient(create_app())
    r = c.get("/api/v1/model/card")
    assert r.status_code == 200 and "pr_auc" in r.json()


def test_08_api_predict_endpoint():
    c = TestClient(create_app())
    r = c.post("/api/v1/predict", json={"amount_usd": 900, "tx_velocity_1h": 8, "distance_km": 250, "account_age_days": 10, "is_foreign": 1})
    assert r.status_code == 200 and r.json()["decision"] == "FLAG_FRAUD"


def test_09_api_rejects_invalid_negative_amount():
    c = TestClient(create_app())
    r = c.post("/api/v1/predict", json={"amount_usd": -10, "tx_velocity_1h": 1, "distance_km": 5, "account_age_days": 100, "is_foreign": 0})
    assert r.status_code == 422


def test_10_api_drift_and_ui_work():
    c = TestClient(create_app())
    assert c.get("/").status_code == 200
    r = c.post("/api/v1/drift/check", json={"live_amounts": [800.0] * 30})
    assert r.status_code == 200 and r.json()["drift_status"] == "CRITICAL_DRIFT"
