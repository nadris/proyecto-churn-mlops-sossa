# Proyecto Churn MLOps

Proyecto de Machine Learning para predecir abandono de clientes (churn) con un flujo simple de MLOps.

## Estructura del repositorio

- `data/`: dataset fuente (`churn.csv`)
- `src/`: scripts de entrenamiento y predicción local
- `api/`: servicio REST (FastAPI)
- `models/`: artefactos entrenados
- `tests/`: pruebas de la API

## Requisitos

- Python 3.10+
- `pip`

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
