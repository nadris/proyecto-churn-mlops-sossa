from fastapi.testclient import TestClient

from api.main import AUTOR, app

client = TestClient(app)

VALID_PAYLOAD = {"edad": 35, "salario": 4500, "productos": 2}


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["estado"] == "ok"
    assert data["autor"] == AUTOR


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "running"
    assert data["modelo_cargado"] is True


def test_info():
    response = client.get("/info")
    assert response.status_code == 200
    data = response.json()
    assert data["autor"] == AUTOR
    assert "variables" in data
    assert "metricas" in data


def test_predict_valid_request():
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["autor"] == AUTOR
    assert data["prediction"] in (0, 1)
    assert "nivel_riesgo" in data
    assert "recomendacion" in data


def test_predict_missing_field():
    payload = {"edad": 35, "salario": 4500}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_wrong_type():
    payload = {"edad": "treinta", "salario": 4500, "productos": 2}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_out_of_range():
    payload = {"edad": 10, "salario": 4500, "productos": 2}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_incoherent_values():
    payload = {"edad": 30, "salario": 1800, "productos": 5}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
