import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.main import app
from app.ml.model import model_manager

TEST_DB_FILE = "./test_sums_db.db"
SQLALCHEMY_DATABASE_URL = f"sqlite:///{TEST_DB_FILE}"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)

LOW_VULNERABILITY_PAYLOAD = {
    "id_familia": "FAM-TEST-01",
    "material_techo": "Concreto o cemento",
    "material_paredes": "Madera",
    "material_piso": "Concreto o cemento",
    "manejo_excretas": "WC",
    "numero_cuartos": 2,
    "numero_habitantes": 2,
    "personas_por_cuarto": 1.0,
    "agua_entubada": True,
    "energia_electrica": True,
    "cocina_con_lena": False,
    "cocina_ubicacion": "dentro_del_dormitorio",
    "red_alcantarillado": True,
    "fosa_septica": False,
    "count_enfermedades_cronicas": 1,
    "count_toxicomanias": 1,
    "vacunacion_completa": False,
    "avg_dias_proteina": 3.0,
    "avg_dias_frutas_verduras": 4.0,
    "avg_dias_cereales": 2.5,
    "ingreso_nivel": 2,
    "escolaridad_promedio": 2.5,
    "total_integrantes": 2,
    "seguridad_social_jefe": False,
}

HIGH_VULNERABILITY_PAYLOAD = {
    "id_familia": "FAM-TEST-EXTREMO",
    "material_techo": "Lámina",
    "material_paredes": "Madera",
    "material_piso": "Tierra",
    "manejo_excretas": "WC",
    "numero_cuartos": 1,
    "numero_habitantes": 7,
    "personas_por_cuarto": 7.0,
    "agua_entubada": False,
    "energia_electrica": True,
    "cocina_con_lena": False,
    "cocina_ubicacion": "fuera_del_dormitorio",
    "red_alcantarillado": False,
    "fosa_septica": False,
    "count_enfermedades_cronicas": 6,
    "count_toxicomanias": 3,
    "vacunacion_completa": False,
    "avg_dias_proteina": 3.71,
    "avg_dias_frutas_verduras": 4.43,
    "avg_dias_cereales": 4.71,
    "ingreso_nivel": 3,
    "escolaridad_promedio": 2.83,
    "total_integrantes": 7,
    "seguridad_social_jefe": False,
}


@pytest.fixture(scope="module", autouse=True)
def setup_database():
    Base.metadata.create_all(bind=engine)
    model_manager.load_model()
    yield
    Base.metadata.drop_all(bind=engine)
    if os.path.exists(TEST_DB_FILE):
        try:
            os.remove(TEST_DB_FILE)
        except OSError:
            pass


def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["project"] == "SUMS - Sistema Unidad Médica de Suchiapa"
    assert data["status"] == "Healthy"
    assert data["model_metadata"]["model_ready"] is True


def test_prediction_success():
    response = client.post("/api/v1/predict", json=LOW_VULNERABILITY_PAYLOAD)
    assert response.status_code == 201
    data = response.json()
    assert data["id_familia"] == "FAM-TEST-01"
    assert "predicted_cluster" in data
    assert data["vulnerability_level"] in ["Bajo", "Medio", "Alto", "Extremo"]
    assert "variables_normalizadas" in data
    assert "personas_por_cuarto" in data["variables_normalizadas"]


def test_prediction_invalid_data():
    payload = LOW_VULNERABILITY_PAYLOAD.copy()
    payload["id_familia"] = "FAM-TEST-02"
    payload["material_techo"] = "Cartón"
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422

    payload["material_techo"] = "Concreto o cemento"
    payload["avg_dias_proteina"] = 8.0
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422


def test_inference_history():
    payload = HIGH_VULNERABILITY_PAYLOAD.copy()
    payload["id_familia"] = "FAM-HIST-01"
    client.post("/api/v1/predict", json=payload)

    response = client.get("/api/v1/history?limit=10")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 1
    assert data[0]["id_familia"] in ["FAM-HIST-01", "FAM-TEST-01"]
    assert "vulnerability_level" in data[0]
    assert "material_techo" in data[0]


def test_retrain_insufficient_data():
    response = client.post("/api/v1/retrain")
    assert response.status_code == 400
    assert "registros" in response.json()["detail"]


def test_retrain_success():
    for index in range(15):
        payload = LOW_VULNERABILITY_PAYLOAD.copy()
        payload["id_familia"] = f"FAM-BATCH-{index}"
        payload["numero_habitantes"] = 2 + (index % 3)
        payload["personas_por_cuarto"] = 1.0 + (index * 0.1)
        payload["ingreso_nivel"] = min(5, index % 6)
        payload["count_enfermedades_cronicas"] = index % 4
        payload["vacunacion_completa"] = index % 2 == 0
        client.post("/api/v1/predict", json=payload)

    response = client.post("/api/v1/retrain")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["records_used"] >= 15
    assert "silhouette_score" in data
    assert "cluster_vulnerability_mapping" in data
