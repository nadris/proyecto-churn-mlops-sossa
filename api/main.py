from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

AUTOR = "Never Adrian Sossa"
MODEL_PATH = Path("models/modelo_churn_v1.joblib")

app = FastAPI(
    title="Servicio ML-Ops - Churn",
    description="API predictiva para estimar abandono de clientes (churn).",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)


class ClienteInput(BaseModel):
    edad: int = Field(..., ge=18, le=65, description="Edad del cliente")
    salario: float = Field(..., ge=1800, le=9000, description="Salario mensual")
    productos: int = Field(..., ge=1, le=5, description="Cantidad de productos contratados")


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


@app.post("/predict")
def predict(cliente: ClienteInput):
    data = pd.DataFrame([cliente.model_dump()])
    prediccion = int(model.predict(data)[0])

    return {
        "autor": AUTOR,
        "prediction": prediccion,
        "entrada": cliente.model_dump(),
    }
