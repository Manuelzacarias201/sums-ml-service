# SUMS - Microservicio de Machine Learning No Supervisado

Microservicio REST en **FastAPI** con **K-Means** para clasificar hogares de Suchiapa en 4 niveles de vulnerabilidad socio-sanitaria (Bajo, Medio, Alto, Extremo), usando variables de la Cédula de Microdiagnóstico Familiar del IMSS-BIENESTAR.

---

## Estructura del proyecto

```text
sums_ml_service/
├── data/                           # Datasets de entrenamiento
│   ├── synthetic_data.csv          # Dataset crudo (4,000 registros)
│   ├── dataset_ML_preparado.csv    # Dataset limpio (generado por EDA.ipynb)
│   ├── ejemplosynthetic.csv        # Placeholder de ejemplo
│   └── README.md
├── app/
│   ├── main.py                     # API FastAPI
│   ├── database.py                 # SQLite + SQLAlchemy
│   ├── models.py                   # Modelo ORM del historial
│   ├── schemas.py                  # Validación Pydantic
│   ├── services/
│   │   └── inference_service.py    # Helpers de persistencia
│   └── ml/
│       ├── dataset.py              # Carga CSV, limpieza y codificación
│       ├── model.py                # Inferencia y re-entrenamiento
│       ├── train_baseline.py       # Entrenamiento desde CSV
│       ├── model.joblib
│       ├── scaler.joblib
│       ├── cluster_mapping.json
│       ├── feature_columns.json
│       └── category_maps.json
├── notebooks/
│   ├── EDA.ipynb                   # Análisis exploratorio (Fase 0)
│   └── Entrenamiento_Modelo_No_Supervisado.ipynb
├── tests/
│   └── test_api.py
├── docs/
├── run.py
└── sums_test_collection.json
```

---

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Coloca `synthetic_data.csv` en la carpeta `data/`.

---

## Entrenar el modelo

```bash
PYTHONPATH=. python app/ml/train_baseline.py
```

---

## Ejecutar el servidor

```bash
python run.py
```

Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Pruebas

```bash
PYTHONPATH=. pytest tests/test_api.py -v
```

---

## Notas

- Si cambias el esquema de la base de datos, elimina `sums_inference_history.db` para que se regenere.
- Los artefactos `.joblib` y metadatos JSON se regeneran al entrenar.
