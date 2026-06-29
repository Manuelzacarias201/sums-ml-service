"""
Helpers para persistir y reconstruir registros de inferencia.
"""

from app.ml.dataset import RAW_FEATURE_COLUMNS
from app.models import InferenceHistory
from app.schemas import HouseholdPredictionRequest


def build_inference_record(
    request: HouseholdPredictionRequest,
    cluster_index: int,
    vulnerability_level: str,
) -> InferenceHistory:
    """Crea un registro ORM a partir de la petición y la predicción."""
    payload = request.model_dump()
    feature_data = {field: payload[field] for field in RAW_FEATURE_COLUMNS}
    return InferenceHistory(
        id_familia=request.id_familia,
        **feature_data,
        predicted_cluster=cluster_index,
        vulnerability_level=vulnerability_level,
    )


def inference_record_to_features(record: InferenceHistory) -> dict:
    """Convierte un registro ORM al diccionario crudo esperado por el modelo."""
    return {field: getattr(record, field) for field in RAW_FEATURE_COLUMNS}
