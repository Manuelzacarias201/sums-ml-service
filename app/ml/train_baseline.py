"""
Entrenamiento baseline del modelo K-Means usando el dataset CSV
de la Cédula de Microdiagnóstico Familiar (IMSS-BIENESTAR).
"""

import json
import os

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from app.ml.dataset import (
    BOOLEAN_COLUMNS,
    NUMERIC_COLUMNS,
    build_category_maps,
    encode_household_features,
    load_household_csv,
    map_clusters_to_vulnerability,
    resolve_csv_path,
    save_preprocessing_artifacts,
)


def train_and_save_model(df: pd.DataFrame | None = None, save_dir: str | None = None):
    """
    Entrena K-Means sobre el CSV limpio, guarda scaler, modelo y metadatos.
    """
    if df is None:
        csv_path = resolve_csv_path()
        print(f"Cargando dataset desde: {csv_path}")
        df = load_household_csv(csv_path)

    if save_dir is None:
        save_dir = os.path.dirname(os.path.abspath(__file__))

    category_maps = build_category_maps(df)
    feature_matrix, feature_columns = encode_household_features(df, category_maps)

    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(feature_matrix)
    scaled_df = pd.DataFrame(scaled_matrix, columns=feature_columns)

    n_clusters = 4
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_df)

    score = float(silhouette_score(scaled_df, labels))
    print(f"Modelo entrenado con {len(df)} registros. Silhouette Score: {score:.4f}")

    cluster_mapping = map_clusters_to_vulnerability(
        kmeans.cluster_centers_.tolist(),
        feature_columns,
        n_clusters=n_clusters,
    )
    print(f"Mapeo de clústeres a vulnerabilidad: {cluster_mapping}")

    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(save_dir, "scaler.joblib"))
    joblib.dump(kmeans, os.path.join(save_dir, "model.joblib"))

    with open(os.path.join(save_dir, "cluster_mapping.json"), "w", encoding="utf-8") as handle:
        json.dump(cluster_mapping, handle, ensure_ascii=False, indent=4)

    save_preprocessing_artifacts(save_dir, feature_columns, category_maps)
    print("Artefactos guardados: model.joblib, scaler.joblib, cluster_mapping.json, feature_columns.json, category_maps.json")

    profile_df = df.copy()
    profile_df["cluster"] = labels
    profile_df["vulnerability"] = profile_df["cluster"].map(cluster_mapping)
    numeric_profile_cols = NUMERIC_COLUMNS + BOOLEAN_COLUMNS
    profiles = (
        profile_df.groupby("vulnerability")[numeric_profile_cols]
        .mean()
        .round(2)
        .to_dict(orient="index")
    )
    print("Resumen de perfiles por clúster:")
    print(json.dumps(profiles, indent=4, ensure_ascii=False))

    return score, cluster_mapping, profiles


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    train_and_save_model()
