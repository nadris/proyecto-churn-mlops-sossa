import json
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("models/modelo_churn_v1.joblib")
METADATA_PATH = Path("models/modelo_churn_v1_metadata.json")

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, encoding="utf-8") as f:
    metadata = json.load(f)

cliente = pd.DataFrame({
    "edad": [35],
    "salario": [4500],
    "productos": [2],
})

pred = model.predict(cliente)
prob = model.predict_proba(cliente)[0][1]

print("Predicción:", int(pred[0]))
print("Probabilidad de churn:", round(prob, 4))
print("Modelo:", metadata["archivo_modelo"])
print("Autor:", metadata["autor"])
