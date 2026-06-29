"""
SUMS Machine Learning Microservice main entry point.
Defines endpoints, startup hooks, CORS policies, logging, and error handling.
"""

from contextlib import asynccontextmanager
import logging
import os
from typing import List

from fastapi import FastAPI, Depends, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.database import engine, get_db, Base
from app.models import InferenceHistory
from app.schemas import (
    HouseholdPredictionRequest,
    HouseholdPredictionResponse,
    InferenceHistoryResponse,
    ModelRetrainResponse
)
from app.ml.model import model_manager
from app.ml.train_baseline import train_and_save_model
from app.services.inference_service import (
    build_inference_record,
    inference_record_to_features,
)

# Configure structured logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("sums_ml_service")

# Metadata for API documentation categories in Swagger
tags_metadata = [
    {
        "name": "General",
        "description": "Endpoints de diagnóstico, salud del servicio y metadatos del sistema.",
    },
    {
        "name": "Machine Learning",
        "description": "Operaciones core de IA, incluyendo predicción y re-entrenamiento del modelo.",
    },
    {
        "name": "Database History",
        "description": "Consulta de historial de inferencias para auditoría y visualización.",
    },
]


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """
    FastAPI lifespan context manager.
    Initializes database tables and verifies model baseline availability.
    """
    logger.info("Iniciando el servidor para %s...", fastapi_app.title)

    # 1. Initialize SQLite Database Tables
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Tablas de base de datos SQLite inicializadas correctamente.")
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.critical("Error al inicializar la base de datos: %s", str(e))

    # 2. Verify model availability.
    # If baseline model artifacts are missing, train them automatically.
    if not model_manager.load_model():
        logger.warning("Artefactos de modelo no encontrados. Iniciando entrenamiento baseline...")
        try:
            train_and_save_model()
            model_manager.load_model()
            logger.info("Entrenamiento baseline completado y modelo cargado con éxito.")
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error crítico durante el entrenamiento baseline en arranque: %s", str(e))

    yield
    logger.info("Apagando el servidor de %s...", fastapi_app.title)


app = FastAPI(
    title="SUMS Machine Learning Microservice",
    description=(
        "Microservicio de Machine Learning No Supervisado para agrupar hogares "
        "según índices de vulnerabilidad socio-sanitaria en Suchiapa (Proyecto SUMS)."
    ),
    version="1.0.0",
    lifespan=lifespan,
    openapi_tags=tags_metadata
)

# Configure CORS Middleware using environment variables for security
allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [origin.strip() for origin in allowed_origins_env.split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],  # Allows all HTTP methods
    allow_headers=["*"],  # Allows all headers
)


@app.get("/", tags=["General"])
async def root():
    """
    Health check y metadatos del servicio.
    Verifica que el servicio esté saludable y el modelo cargado correctamente.
    """
    model_loaded = model_manager.model is not None and model_manager.scaler is not None
    return {
        "project": "SUMS - Sistema Unidad Médica de Suchiapa",
        "service": "Microservicio de IA y Minería de Datos",
        "status": "Healthy" if model_loaded else "Degraded (Model Not Loaded)",
        "version": "1.0.0",
        "model_metadata": {
            "algorithm": "K-Means Clustering",
            "k_clusters": len(model_manager.cluster_mapping) if model_loaded else 0,
            "vulnerability_levels": (
                list(model_manager.cluster_mapping.values()) if model_loaded else []
            ),
            "model_ready": model_loaded
        }
    }


@app.post(
    "/api/v1/predict",
    response_model=HouseholdPredictionResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Machine Learning"]
)
async def predict_vulnerability(
    request: HouseholdPredictionRequest,
    db: Session = Depends(get_db)
):
    """
    Endpoint de Inferencia de Vulnerabilidad.
    - Valida y pre-procesa la información de la cédula familiar del hogar.
    - Ejecuta el algoritmo de agrupamiento K-Means.
    - Almacena de forma anónima la petición y predicción en la base de datos relacional.
    - Retorna el clúster, nivel asignado y valores normalizados.
    """
    try:
        # Convert request to dictionary
        household_data = request.model_dump()

        # Perform machine learning prediction
        cluster_index, vulnerability_level, normalized_vars = (
            model_manager.predict(household_data)
        )

        db_inference = build_inference_record(
            request, cluster_index, vulnerability_level
        )
        db.add(db_inference)
        db.commit()
        db.refresh(db_inference)
        
        logger.info("Inferencia exitosa guardada para familia: %s (Clúster: %d - %s)",
                    request.id_familia, cluster_index, vulnerability_level)

        # Return response
        return HouseholdPredictionResponse(
            id_familia=request.id_familia,
            predicted_cluster=cluster_index,
            vulnerability_level=vulnerability_level,
            variables_normalizadas=normalized_vars
        )

    except RuntimeError as e:
        db.rollback()
        logger.error("Fallo de servicio durante predicción: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e)
        ) from e
    except Exception as e:
        db.rollback()
        logger.error("Error inesperado en endpoint predict: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error al procesar la inferencia: {str(e)}"
        ) from e


@app.get(
    "/api/v1/history",
    response_model=List[InferenceHistoryResponse],
    tags=["Database History"]
)
async def get_inference_history(
    limit: int = Query(50, ge=1, le=500, description="Límite máximo de registros a retornar"),
    offset: int = Query(0, ge=0, description="Número de registros a omitir (paginación)"),
    db: Session = Depends(get_db)
):
    """
    Endpoint de Historial de Inferencias.
    Retorna los registros socio-sanitarios históricos guardados de forma paginada.
    Útil para poblar mapas de calor y tableros preventivos comunitarios en Suchiapa.
    """
    try:
        history = (
            db.query(InferenceHistory)
            .order_by(InferenceHistory.created_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return history
    except Exception as e:
        logger.error("Error al consultar base de datos en history: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error al obtener el historial de la base de datos: {str(e)}"
        ) from e


@app.post(
    "/api/v1/retrain",
    response_model=ModelRetrainResponse,
    tags=["Machine Learning"]
)
async def retrain_model(db: Session = Depends(get_db)):
    """
    Endpoint de Re-entrenamiento del Modelo.
    Extrae todos los registros acumulados en el historial de SQLite y re-entrena
    los pesos de K-Means y Standard Scaler en caliente para adaptarse al contexto de Suchiapa.
    """
    try:
        # Fetch all records
        records = db.query(InferenceHistory).all()

        # Validate count
        if len(records) < 15:
            logger.warning("Intento de re-entrenamiento rechazado por datos insuficientes (%d < 15)",
                           len(records))
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Se requieren al menos 15 registros históricos para "
                    f"re-entrenar. Total actual: {len(records)}."
                )
            )

        # Convert records to dictionary format compatible with training script
        db_records = [inference_record_to_features(record) for record in records]

        # Retrain
        silhouette_score_val, cluster_mapping = (
            model_manager.retrain_from_records(db_records)
        )

        # Re-run predictions for all database records to maintain consistency
        for record in records:
            cluster, level, _ = model_manager.predict(inference_record_to_features(record))
            record.predicted_cluster = cluster
            record.vulnerability_level = level
        db.commit()
        
        logger.info("Modelo re-entrenado con éxito en producción utilizando %d registros.",
                    len(db_records))

        return ModelRetrainResponse(
            message=(
                "El modelo se ha re-entrenado y actualizado "
                "correctamente con datos históricos reales."
            ),
            status="success",
            records_used=len(db_records),
            silhouette_score=silhouette_score_val,
            cluster_vulnerability_mapping={
                str(k): v for k, v in cluster_mapping.items()
            }
        )

    except HTTPException as e:
        db.rollback()
        raise e
    except ValueError as e:
        db.rollback()
        logger.error("Error de parámetros en re-entrenamiento: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        ) from e
    except Exception as e:
        db.rollback()
        logger.error("Error crítico durante re-entrenamiento: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error durante el re-entrenamiento del modelo: {str(e)}"
        ) from e
