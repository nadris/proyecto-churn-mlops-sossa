# Proyecto Churn MLOps

Proyecto de Machine Learning para predecir abandono de clientes (churn) con un flujo simple de MLOps: datos, entrenamiento, serialización del modelo y exposición por API.

**Autor:** Never Adrian Sossa

## Qué incluye este proyecto

- Entrenamiento de modelo de clasificación con `scikit-learn`
- Dataset de churn en `data/churn.csv`
- API REST con FastAPI para consultar predicciones
- Metadatos y métricas del modelo en `models/`
- Endpoint informativo `/info` y respuesta enriquecida en `/predict`
- Dockerfile para ejecución en contenedor
- Pruebas de endpoints válidos e inválidos

## Estructura del repositorio

- `data/`: dataset fuente (`churn.csv`)
- `src/`: scripts de entrenamiento y predicción local
- `api/`: servicio REST (FastAPI)
- `models/`: artefactos entrenados y documentación de métricas
- `tests/`: pruebas de la API

## Requisitos

- Python 3.10+ (recomendado 3.12)
- `pip`
- (Opcional) Docker Desktop para despliegue en contenedor

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Flujo rápido (end-to-end)

### 1) Entrenar modelo

```bash
python3 src/train.py
```

Este script genera:

- `models/modelo_churn_v1.joblib`
- `models/modelo_churn_v1_metadata.json`
- `models/metricas_modelo.md`

### 2) Predicción local por script

```bash
python3 src/predict.py
```

### 3) Levantar API local

```bash
uvicorn main:app --app-dir api --host 0.0.0.0 --port 8001 --reload
```

Documentación interactiva: [http://localhost:8001/docs](http://localhost:8001/docs)

### 4) Probar endpoints

En otra terminal:

```bash
# Raíz
curl http://localhost:8001/

# Salud del servicio
curl http://localhost:8001/health

# Información del modelo (mejora personal)
curl http://localhost:8001/info

# Predicción válida
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"edad": 35, "salario": 4500, "productos": 2}'

# Campo faltante
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"edad": 35, "salario": 4500}'

# Tipo incorrecto
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"edad": "treinta", "salario": 4500, "productos": 2}'

# Valor fuera de rango
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"edad": 10, "salario": 4500, "productos": 2}'
```

Respuesta esperada en `/predict` (válida):

```json
{
  "autor": "Never Adrian Sossa",
  "prediction": 0,
  "probabilidad_churn": 0.23,
  "nivel_riesgo": "bajo",
  "recomendacion": "Cliente con bajo riesgo de abandono; mantener seguimiento rutinario.",
  "entrada": {"edad": 35, "salario": 4500, "productos": 2}
}
```

## Mejoras técnicas implementadas

1. **Endpoint `/info`**: expone versión del modelo, autor, variables y métricas.
2. **Respuesta enriquecida en `/predict`**: incluye probabilidad, nivel de riesgo y recomendación breve.
3. **Validaciones adicionales**: rangos por variable y regla de coherencia salario/productos.

## Docker

### Build de imagen

```bash
docker build -t churn-api .
```

### Ejecutar contenedor

```bash
docker run --rm -p 8001:8000 churn-api
```

Luego probar:

```bash
curl http://localhost:8001/health
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"edad": 35, "salario": 4500, "productos": 2}'
```

## Dataset

Archivo: `data/churn.csv`

Columnas:

- `edad` (18-65)
- `salario` (1800-9000)
- `productos` (1-5)
- `churn` (0 = no churn, 1 = churn)

## Pruebas

```bash
pytest -q
```

## Troubleshooting rápido

- Error al cargar app con Uvicorn: usa el comando recomendado con `--app-dir api`.
- Error de modelo no encontrado: ejecuta primero `python3 src/train.py`.
- Error de Docker daemon: inicia Docker Desktop antes de ejecutar `docker build` o `docker run`.

## Reflexión

Una API mínima que solo confirma que el servicio está activo (por ejemplo, un `/health` básico) únicamente indica disponibilidad del proceso. En cambio, una API predictiva preparada para ser consumida por otro sistema incorpora contrato de entrada/salida, validación de datos, carga del modelo, metadatos, manejo de errores y respuestas interpretables; de ese modo otro sistema puede integrarla de forma confiable, automatizar decisiones y auditar resultados sin depender de intervención manual.
