"""
Carga, limpieza y codificación de features para el dataset de la Cédula
de Microdiagnóstico Familiar (IMSS-BIENESTAR).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Columnas que no deben usarse para entrenamiento (PII o etiquetas objetivo)
DROP_COLUMNS = [
    "nombre_informante",
    "domicilio",
    "colonia",
    "localidad",
    "score_total",
    "nivel_riesgo",
]

CATEGORICAL_COLUMNS = [
    "material_techo",
    "material_paredes",
    "material_piso",
    "manejo_excretas",
    "cocina_ubicacion",
]

BOOLEAN_COLUMNS = [
    "agua_entubada",
    "energia_electrica",
    "cocina_con_lena",
    "red_alcantarillado",
    "fosa_septica",
    "vacunacion_completa",
    "seguridad_social_jefe",
]

NUMERIC_COLUMNS = [
    "numero_cuartos",
    "numero_habitantes",
    "personas_por_cuarto",
    "count_enfermedades_cronicas",
    "count_toxicomanias",
    "avg_dias_proteina",
    "avg_dias_frutas_verduras",
    "avg_dias_cereales",
    "ingreso_nivel",
    "escolaridad_promedio",
    "total_integrantes",
]

RAW_FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS + BOOLEAN_COLUMNS

VULNERABILITY_POSITIVE_FEATURES = {
    "personas_por_cuarto": 1.5,
    "count_enfermedades_cronicas": 1.2,
    "count_toxicomanias": 1.0,
    "cocina_con_lena": 1.0,
    "numero_habitantes": 0.5,
}

VULNERABILITY_NEGATIVE_FEATURES = {
    "agua_entubada": 1.2,
    "energia_electrica": 1.0,
    "vacunacion_completa": 1.2,
    "ingreso_nivel": 1.5,
    "escolaridad_promedio": 1.0,
    "avg_dias_proteina": 0.8,
    "avg_dias_frutas_verduras": 0.8,
    "avg_dias_cereales": 0.8,
    "seguridad_social_jefe": 0.8,
}

VULNERABILITY_CATEGORICAL_PATTERNS = {
    "Tierra": 1.2,
    "Lámina": 1.0,
    "Letrina": 1.0,
    "Al ras de suelo": 0.8,
    "dentro_del_dormitorio": 0.6,
}


PREPARED_DATASET_FILENAME = "dataset_ML_preparado.csv"
RAW_DATASET_CANDIDATES = ("synthetic_data.csv", "ejemplosynthetic.csv")


def get_data_dir() -> Path:
    """Directorio raíz `data/` del microservicio."""
    return Path(__file__).resolve().parents[2] / "data"


def resolve_raw_csv_path() -> Path:
    """Resuelve el CSV crudo de origen (antes del feature engineering)."""
    data_dir = get_data_dir()
    for filename in RAW_DATASET_CANDIDATES:
        candidate = data_dir / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No se encontró un dataset crudo en {data_dir}. "
        "Coloca synthetic_data.csv o ejemplosynthetic.csv en la carpeta data/."
    )


def resolve_csv_path() -> Path:
    """
    Resuelve la ruta del CSV de entrenamiento.
    Prioridad: dataset_ML_preparado.csv > synthetic_data.csv > ejemplosynthetic.csv
    """
    data_dir = get_data_dir()
    for filename in (PREPARED_DATASET_FILENAME, *RAW_DATASET_CANDIDATES):
        candidate = data_dir / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No se encontró un dataset en {data_dir}. "
        f"Coloca {PREPARED_DATASET_FILENAME}, synthetic_data.csv o "
        "ejemplosynthetic.csv en la carpeta data/."
    )


def export_prepared_dataset(
    source_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Limpia el CSV crudo y exporta el dataset listo para el pipeline de ML.
    Elimina PII y etiquetas objetivo para evitar data leakage.
    """
    source = source_path or resolve_raw_csv_path()
    destination = output_path or (get_data_dir() / PREPARED_DATASET_FILENAME)
    prepared_df = load_household_csv(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    prepared_df.to_csv(destination, index=False)
    return destination


def load_household_csv(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Lee y limpia el CSV eliminando columnas PII y etiquetas objetivo."""
    path = csv_path or resolve_csv_path()
    df = pd.read_csv(path)
    existing_drop = [col for col in DROP_COLUMNS if col in df.columns]
    df = df.drop(columns=existing_drop)
    missing = [col for col in RAW_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"El CSV no contiene las columnas requeridas: {missing}")
    return df[RAW_FEATURE_COLUMNS].copy()


def build_category_maps(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Construye mapas de categorías ordenados para codificación one-hot estable."""
    category_maps: Dict[str, List[str]] = {}
    for column in CATEGORICAL_COLUMNS:
        category_maps[column] = sorted(df[column].astype(str).unique().tolist())
    return category_maps


def encode_household_features(
    records: pd.DataFrame | List[Dict[str, Any]],
    category_maps: Dict[str, List[str]],
    feature_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Convierte registros crudos a matriz numérica lista para StandardScaler/KMeans.
    """
    if isinstance(records, list):
        df = pd.DataFrame(records)
    else:
        df = records.copy()

    for column in BOOLEAN_COLUMNS:
        df[column] = df[column].astype(int)

    encoded_parts = [df[NUMERIC_COLUMNS + BOOLEAN_COLUMNS].copy()]

    dummy_frames = []
    for column in CATEGORICAL_COLUMNS:
        categories = category_maps[column]
        cat_series = pd.Categorical(df[column].astype(str), categories=categories)
        dummies = pd.get_dummies(cat_series, prefix=column, dtype=int)
        dummy_frames.append(dummies)

    encoded = pd.concat(encoded_parts + dummy_frames, axis=1)

    if feature_columns is None:
        feature_columns = encoded.columns.tolist()
    else:
        encoded = encoded.reindex(columns=feature_columns, fill_value=0)

    return encoded, feature_columns


def compute_cluster_vulnerability_score(
    centroid: List[float], feature_columns: List[str]
) -> float:
    """Calcula puntaje de vulnerabilidad a partir del centroide normalizado."""
    index_map = {name: idx for idx, name in enumerate(feature_columns)}
    score = 0.0

    for feature, weight in VULNERABILITY_POSITIVE_FEATURES.items():
        if feature in index_map:
            score += centroid[index_map[feature]] * weight

    for feature, weight in VULNERABILITY_NEGATIVE_FEATURES.items():
        if feature in index_map:
            score -= centroid[index_map[feature]] * weight

    for column_name, centroid_value in zip(feature_columns, centroid):
        for pattern, weight in VULNERABILITY_CATEGORICAL_PATTERNS.items():
            if column_name.endswith(f"_{pattern}"):
                score += centroid_value * weight

    return score


def map_clusters_to_vulnerability(
    centroids: List[List[float]],
    feature_columns: List[str],
    n_clusters: int = 4,
) -> Dict[int, str]:
    """Ordena clústeres de menor a mayor vulnerabilidad."""
    cluster_scores = []
    for cluster_idx in range(n_clusters):
        score = compute_cluster_vulnerability_score(
            centroids[cluster_idx], feature_columns
        )
        cluster_scores.append((cluster_idx, score))

    sorted_clusters = sorted(cluster_scores, key=lambda item: item[1])
    labels = ["Bajo", "Medio", "Alto", "Extremo"]
    if n_clusters < 4:
        labels = labels[-n_clusters:]

    return {
        int(cluster_idx): labels[rank]
        for rank, (cluster_idx, _) in enumerate(sorted_clusters)
    }


def save_preprocessing_artifacts(
    save_dir: str,
    feature_columns: List[str],
    category_maps: Dict[str, List[str]],
) -> None:
    """Persiste metadatos de preprocesamiento junto al modelo."""
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "feature_columns.json"), "w", encoding="utf-8") as handle:
        json.dump(feature_columns, handle, ensure_ascii=False, indent=4)
    with open(os.path.join(save_dir, "category_maps.json"), "w", encoding="utf-8") as handle:
        json.dump(category_maps, handle, ensure_ascii=False, indent=4)


def load_preprocessing_artifacts(
    model_dir: str,
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Carga metadatos de preprocesamiento desde disco."""
    with open(os.path.join(model_dir, "feature_columns.json"), "r", encoding="utf-8") as handle:
        feature_columns = json.load(handle)
    with open(os.path.join(model_dir, "category_maps.json"), "r", encoding="utf-8") as handle:
        category_maps = json.load(handle)
    return feature_columns, category_maps
