# Datos de entrenamiento SUMS

Coloca aquí el archivo **`synthetic_data.csv`** (4,000 registros de la Cédula de Microdiagnóstico Familiar).

## Archivos

| Archivo | Descripción |
|---------|-------------|
| `synthetic_data.csv` | Dataset crudo con variables de la cédula (incluye PII y etiquetas) |
| `dataset_ML_preparado.csv` | Dataset limpio generado por el EDA (sin PII ni etiquetas objetivo) |
| `ejemplosynthetic.csv` | Placeholder de ejemplo |

## Prioridad de carga del pipeline ML

1. `dataset_ML_preparado.csv` (salida del notebook `EDA.ipynb`)
2. `synthetic_data.csv`
3. `ejemplosynthetic.csv`

## Generar el dataset preparado

Desde la raíz del microservicio:

```bash
PYTHONPATH=. python -c "from app.ml.dataset import export_prepared_dataset; print(export_prepared_dataset())"
```

O ejecuta la sección final del notebook `notebooks/EDA.ipynb`.
