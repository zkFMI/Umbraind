from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_home():
    assert client.get("/api/health").json()["ok"] is True
    home = client.get("/")
    assert home.status_code == 200
    assert "Umbraind" in home.text


def test_review_horizon_requires_actual_worker(monkeypatch):
    detail = client.get("/api/cases/horizon-balloon").json()
    assert detail["credit_target_owner"] == "harbor"
    by_bank = {f["institution_id"]: f for f in detail["files"]}
    assert by_bank["harbor"]["inputs_credit_target"] is True
    assert by_bank["northbridge"]["inputs_credit_target"] is False
    assert by_bank["cedar"]["inputs_credit_target"] is False
    assert "SYSTEM POLICY" in by_bank["harbor"]["system_prompt"]

    assert by_bank["harbor"]["structured_reference"]["available_cash"] == 42_000_000
    monkeypatch.delenv("UMBRA_NATIVE_URL", raising=False)
    response = client.post("/api/review", json={"case_id": "horizon-balloon"})
    assert response.status_code == 503
    assert "no recorded result" in response.json()["detail"]
