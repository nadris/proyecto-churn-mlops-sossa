import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

AUTOR = "Never Adrian Sossa"
MODEL_VERSION = "v1"
MODEL_PATH = Path("models/modelo_churn_v1.joblib")
METADATA_PATH = Path("models/modelo_churn_v1_metadata.json")
METRICS_PATH = Path("models/metricas_modelo.md")

df = pd.read_csv("data/churn.csv")

X = df.drop("churn", axis=1)
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
precision = precision_score(y_test, pred)
recall = recall_score(y_test, pred)
f1 = f1_score(y_test, pred)

metrics = {
    "accuracy": round(accuracy, 4),
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "f1_score": round(f1, 4),
}

print("MODELO BASE")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

metadata = {
    "version": MODEL_VERSION,
    "autor": AUTOR,
    "fecha_entrenamiento": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "algoritmo": "RandomForestClassifier",
    "variables": list(X.columns),
    "rango_variables": {
        "edad": {"min": 18, "max": 65},
        "salario": {"min": 1800, "max": 9000},
        "productos": {"min": 1, "max": 5},
    },
    "metricas": metrics,
    "archivo_modelo": MODEL_PATH.name,
}

with open(METADATA_PATH, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

metrics_md = f"""# Métricas del modelo churn {MODEL_VERSION}

**Autor:** {AUTOR}  
**Fecha de entrenamiento:** {metadata["fecha_entrenamiento"]}  
**Algoritmo:** RandomForestClassifier

## Resultados en conjunto de prueba

| Métrica   | Valor   |
|-----------|---------|
| Accuracy  | {metrics["accuracy"]:.4f} |
| Precision | {metrics["precision"]:.4f} |
| Recall    | {metrics["recall"]:.4f} |
| F1 Score  | {metrics["f1_score"]:.4f} |

## Variables de entrada

- `edad` (18-65)
- `salario` (1800-9000)
- `productos` (1-5)
"""

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    f.write(metrics_md)

print(f"\nModelo guardado en: {MODEL_PATH}")
print(f"Metadatos guardados en: {METADATA_PATH}")
print(f"Métricas guardadas en: {METRICS_PATH}")
