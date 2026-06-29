import json
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from app.ml.dataset import (
    CATEGORICAL_COLUMNS,
    RAW_FEATURE_COLUMNS,
    encode_household_features,
    load_preprocessing_artifacts,
    map_clusters_to_vulnerability,
    save_preprocessing_artifacts,
)


class VulnerabilityModelManager:
    def __init__(self):
        self.model_dir = os.path.dirname(os.path.abspath(__file__))
        self.scaler_path = os.path.join(self.model_dir, "scaler.joblib")
        self.model_path = os.path.join(self.model_dir, "model.joblib")
        self.mapping_path = os.path.join(self.model_dir, "cluster_mapping.json")

        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[KMeans] = None
        self.cluster_mapping: Dict[int, str] = {}
        self.feature_columns: List[str] = []
        self.category_maps: Dict[str, List[str]] = {}

        self.load_model()

    def load_model(self) -> bool:
        """Carga modelo, escalador y metadatos de preprocesamiento desde disco."""
        try:
            required_files = (
                self.scaler_path,
                self.model_path,
                self.mapping_path,
                os.path.join(self.model_dir, "feature_columns.json"),
                os.path.join(self.model_dir, "category_maps.json"),
            )
            if not all(os.path.exists(path) for path in required_files):
                return False

            self.scaler = joblib.load(self.scaler_path)
            self.model = joblib.load(self.model_path)
            with open(self.mapping_path, "r", encoding="utf-8") as handle:
                mapping_data = json.load(handle)
                self.cluster_mapping = {int(key): value for key, value in mapping_data.items()}

            self.feature_columns, self.category_maps = load_preprocessing_artifacts(self.model_dir)
            return True
        except Exception as exc:
            print(f"Error loading model artifacts: {str(exc)}")
            return False

    def _prepare_feature_matrix(self, household_data: Dict[str, Any]) -> pd.DataFrame:
        """Convierte un registro crudo en la matriz codificada esperada por el modelo."""
        raw_record = {field: household_data[field] for field in RAW_FEATURE_COLUMNS}
        encoded, _ = encode_household_features(
            [raw_record],
            self.category_maps,
            feature_columns=self.feature_columns,
        )
        return encoded

    def predict(self, household_data: Dict[str, Any]) -> Tuple[int, str, Dict[str, float]]:
        """
        Ejecuta inferencia sobre un hogar.
        Retorna clúster, nivel de vulnerabilidad y variables normalizadas.
        """
        if self.model is None or self.scaler is None:
            if not self.load_model():
                raise RuntimeError("El modelo no está entrenado ni cargado en el sistema.")

        features_df = self._prepare_feature_matrix(household_data)
        scaled_matrix = self.scaler.transform(features_df)
        normalized_vars = {
            self.feature_columns[index]: float(scaled_matrix[0][index])
            for index in range(len(self.feature_columns))
        }

        cluster_index = int(self.model.predict(scaled_matrix)[0])
        vulnerability_level = self.cluster_mapping.get(cluster_index, "Desconocido")
        return cluster_index, vulnerability_level, normalized_vars

    def retrain_from_records(self, db_records: List[Dict[str, Any]]) -> Tuple[float, Dict[int, str]]:
        """Re-entrena el modelo con registros históricos almacenados en SQLite."""
        if len(db_records) < 15:
            raise ValueError(
                "Se requieren al menos 15 registros históricos para re-entrenar el modelo."
            )

        df = pd.DataFrame(db_records)
        category_maps = self.category_maps or {
            column: sorted(df[column].astype(str).unique().tolist())
            for column in CATEGORICAL_COLUMNS
        }
        feature_matrix, feature_columns = encode_household_features(df, category_maps)

        scaler = StandardScaler()
        scaled_matrix = scaler.fit_transform(feature_matrix)
        scaled_df = pd.DataFrame(scaled_matrix, columns=feature_columns)

        n_clusters = 4
        if len(db_records) < n_clusters:
            n_clusters = max(2, len(db_records) // 2)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(scaled_df)
        sil_score = float(silhouette_score(scaled_df, labels))

        cluster_mapping = map_clusters_to_vulnerability(
            kmeans.cluster_centers_.tolist(),
            feature_columns,
            n_clusters=n_clusters,
        )

        joblib.dump(scaler, self.scaler_path)
        joblib.dump(kmeans, self.model_path)
        with open(self.mapping_path, "w", encoding="utf-8") as handle:
            json.dump(cluster_mapping, handle, ensure_ascii=False, indent=4)

        save_preprocessing_artifacts(self.model_dir, feature_columns, category_maps)
        self.load_model()
        return sil_score, cluster_mapping


model_manager = VulnerabilityModelManager()
