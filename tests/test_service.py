import pytest

from service.app import create_app
from service.predict import build_features

FLAT = {"area": 62.5, "rooms": 2, "floor": 6, "total_floors": 12}


@pytest.fixture
def client(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "API_TOKEN": "",
            "MODEL_NAME": "baseline_const",
            "HISTORY_DB": tmp_path / "test.db",
        }
    )
    return app.test_client()


def test_form_and_api(client):
    assert "Оценить" in client.get("/").text
    response = client.post("/api/numbers", json=FLAT)
    assert response.status_code == 200
    assert response.json == {"status": "success", "data": 10_000_000}


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {},
        {**FLAT, "floor": 13},
        {**FLAT, "rooms": 1.5},
        {**FLAT, "area": "nan"},
        {**FLAT, "rooms": True},
        {**FLAT, "area": -1},
    ],
)
def test_bad_request(client, body):
    assert client.post("/api/numbers", json=body).status_code == 400


def test_feature_contract():
    assert build_features(40, 4, 9, 9) == [40, 9, 0, 0, 1, 0, 1]
    assert build_features(32, 0, 1, 5) == [32, 5, 0, 0, 0, 1, 0]


def test_optional_bearer(tmp_path):
    client = create_app(
        {
            "TESTING": True,
            "API_TOKEN": "fixture",
            "MODEL_NAME": "baseline_const",
            "HISTORY_DB": tmp_path / "test.db",
        }
    ).test_client()
    assert client.post("/api/numbers", json=FLAT).status_code == 401
    headers = {"Authorization": "Bearer fixture"}
    assert client.post("/api/numbers", json=FLAT, headers=headers).status_code == 200
