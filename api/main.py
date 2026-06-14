import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

AUTOR = "Never Adrian Sossa"
MODEL_PATH = Path("models/modelo_churn_v1.joblib")
METADATA_PATH = Path("models/modelo_churn_v1_metadata.json")

app = FastAPI(
    title="Servicio ML-Ops - Churn",
    description="API predictiva para estimar abandono de clientes (churn).",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, encoding="utf-8") as f:
    metadata = json.load(f)


class ClienteInput(BaseModel):
    edad: int = Field(..., ge=18, le=65, description="Edad del cliente")
    salario: float = Field(..., ge=1800, le=9000, description="Salario mensual")
    productos: int = Field(..., ge=1, le=5, description="Cantidad de productos contratados")


def _nivel_riesgo(probabilidad: float) -> str:
    if probabilidad >= 0.75:
        return "alto"
    if probabilidad >= 0.45:
        return "medio"
    return "bajo"


def _recomendacion(prediccion: int, nivel: str) -> str:
    if prediccion == 1:
        if nivel == "alto":
            return "Contactar al cliente con una oferta de retención prioritaria."
        return "Monitorear comportamiento y ofrecer beneficios personalizados."
    return "Cliente con bajo riesgo de abandono; mantener seguimiento rutinario."


@app.get("/")
def inicio():
    return {
        "mensaje": "Servicio ML-Ops activo",
        "estado": "ok",
        "autor": AUTOR,
    }


@app.get("/health")
def health():
    return {
        "status": "running",
        "modelo_cargado": MODEL_PATH.exists(),
        "autor": AUTOR,
    }


@app.get("/info")
def info():
    return {
        "autor": AUTOR,
        "version_modelo": metadata["version"],
        "fecha_entrenamiento": metadata["fecha_entrenamiento"],
        "algoritmo": metadata["algoritmo"],
        "variables": metadata["variables"],
        "rango_variables": metadata["rango_variables"],
        "metricas": metadata["metricas"],
    }


@app.post("/predict")
def predict(cliente: ClienteInput):
    if cliente.salario <= 2000 and cliente.productos > 4:
        raise HTTPException(
            status_code=422,
            detail="Combinación incoherente: salario bajo con más de 4 productos.",
        )

    data = pd.DataFrame([cliente.model_dump()])
    prediccion = int(model.predict(data)[0])
    probabilidad = float(model.predict_proba(data)[0][1])
    nivel = _nivel_riesgo(probabilidad)

    return {
        "autor": AUTOR,
        "prediction": prediccion,
        "probabilidad_churn": round(probabilidad, 4),
        "nivel_riesgo": nivel,
        "recomendacion": _recomendacion(prediccion, nivel),
        "entrada": cliente.model_dump(),
    }
