from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

HEAT = {
    "complaint_type": "HEAT/HOT WATER",
    "agency": "HPD",
    "descriptor": "ENTIRE BUILDING",
    "location_type": "RESIDENTIAL BUILDING",
    "borough": "BROOKLYN",
    "created_at": "2024-12-01T09:30:00",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_resolution_returns_positive_hours():
    r = client.post("/predict/resolution", json=HEAT)
    assert r.status_code == 200
    body = r.json()
    assert body["expected_hours"] > 0
    assert body["unseen_values"] == []


def test_category_probabilities_sum_to_one():
    r = client.post("/predict/category", json=HEAT)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_group"] == "Housing"
    assert abs(sum(body["probabilities"].values()) - 1) < 0.01


def test_unknown_borough_is_reported_not_fatal():
    r = client.post("/predict/resolution", json={**HEAT, "borough": "ATLANTIS"})
    assert r.status_code == 200
    assert "borough" in r.json()["unseen_values"]


def test_missing_field_is_rejected():
    bad = {k: v for k, v in HEAT.items() if k != "agency"}
    assert client.post("/predict/resolution", json=bad).status_code == 422


def test_priority_limit_is_respected():
    r = client.get("/priority/top", params={"limit": 3})
    assert r.status_code == 200
    assert len(r.json()) == 3