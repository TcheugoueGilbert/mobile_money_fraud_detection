import pytest
from fastapi.testclient import TestClient

from momofraud.config import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "models" / "xgb_fraud.json").exists(),
                                reason="trained model not available - run the pipeline first")

FRAUD = {"step": 744, "type": "TRANSFER", "amount": 181000.0, "nameOrig": "C1", "oldbalanceOrg": 181000.0,
         "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
LEGIT = {"step": 745, "type": "CASH_OUT", "amount": 1500.0, "nameOrig": "C3", "oldbalanceOrg": 90000.0,
         "newbalanceOrig": 88500.0, "nameDest": "C4", "oldbalanceDest": 20000.0, "newbalanceDest": 21500.0}


@pytest.fixture(scope="module")
def client():
    from momofraud.api import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_fraud_vs_legit_scores(client):
    f = client.post("/score?explain=true", json=FRAUD).json()
    l = client.post("/score", json=LEGIT).json()
    assert f["is_alert"] is True and f["score"] > l["score"]
    assert l["is_alert"] is False
    assert len(f["top_factors"]) == 3


def test_payment_not_scored(client):
    tx = dict(LEGIT, type="PAYMENT", step=746)
    r = client.post("/score", json=tx).json()
    assert r["scored"] is False and r["is_alert"] is False


def test_validation_error(client):
    assert client.post("/score", json={"step": 1}).status_code == 422
