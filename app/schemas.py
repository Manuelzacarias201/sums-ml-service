from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MaterialTecho = Literal["Concreto o cemento", "Lámina", "Madera"]
MaterialParedes = Literal["Concreto o cemento", "Lámina", "Madera"]
MaterialPiso = Literal["Concreto o cemento", "Tierra", "Madera"]
ManejoExcretas = Literal["WC", "Al ras de suelo", "Letrina"]
CocinaUbicacion = Literal["dentro_del_dormitorio", "fuera_del_dormitorio"]


class HouseholdBase(BaseModel):
    id_familia: str = Field(
        ...,
        json_schema_extra={"example": "FAM-8492"},
        description="Identificador único anonimizado de la familia",
    )
    material_techo: MaterialTecho = Field(
        ...,
        json_schema_extra={"example": "Concreto o cemento"},
        description="Material predominante del techo",
    )
    material_paredes: MaterialParedes = Field(
        ...,
        json_schema_extra={"example": "Concreto o cemento"},
        description="Material predominante de las paredes",
    )
    material_piso: MaterialPiso = Field(
        ...,
        json_schema_extra={"example": "Concreto o cemento"},
        description="Material predominante del piso",
    )
    manejo_excretas: ManejoExcretas = Field(
        ...,
        json_schema_extra={"example": "WC"},
        description="Tipo de manejo de excretas en la vivienda",
    )
    numero_cuartos: int = Field(
        ...,
        ge=1,
        json_schema_extra={"example": 2},
        description="Número de cuartos en la vivienda",
    )
    numero_habitantes: int = Field(
        ...,
        ge=1,
        json_schema_extra={"example": 4},
        description="Número de personas que habitan la vivienda",
    )
    personas_por_cuarto: float = Field(
        ...,
        ge=0.0,
        json_schema_extra={"example": 2.0},
        description="Relación de personas por cuarto",
    )
    agua_entubada: bool = Field(
        ...,
        json_schema_extra={"example": True},
        description="True si la vivienda cuenta con agua entubada",
    )
    energia_electrica: bool = Field(
        ...,
        json_schema_extra={"example": True},
        description="True si la vivienda cuenta con energía eléctrica",
    )
    cocina_con_lena: bool = Field(
        ...,
        json_schema_extra={"example": False},
        description="True si la cocina utiliza leña o carbón",
    )
    cocina_ubicacion: CocinaUbicacion = Field(
        ...,
        json_schema_extra={"example": "fuera_del_dormitorio"},
        description="Ubicación de la cocina respecto al dormitorio",
    )
    red_alcantarillado: bool = Field(
        ...,
        json_schema_extra={"example": True},
        description="True si la vivienda está conectada a red de alcantarillado",
    )
    fosa_septica: bool = Field(
        ...,
        json_schema_extra={"example": False},
        description="True si la vivienda cuenta con fosa séptica",
    )
    count_enfermedades_cronicas: int = Field(
        ...,
        ge=0,
        json_schema_extra={"example": 1},
        description="Número de integrantes con enfermedades crónicas",
    )
    count_toxicomanias: int = Field(
        ...,
        ge=0,
        json_schema_extra={"example": 0},
        description="Número de integrantes con toxicomanías",
    )
    vacunacion_completa: bool = Field(
        ...,
        json_schema_extra={"example": True},
        description="True si el esquema de vacunación está completo",
    )
    avg_dias_proteina: float = Field(
        ...,
        ge=0.0,
        le=7.0,
        json_schema_extra={"example": 4.0},
        description="Promedio semanal de días con consumo de proteína",
    )
    avg_dias_frutas_verduras: float = Field(
        ...,
        ge=0.0,
        le=7.0,
        json_schema_extra={"example": 3.5},
        description="Promedio semanal de días con consumo de frutas y verduras",
    )
    avg_dias_cereales: float = Field(
        ...,
        ge=0.0,
        le=7.0,
        json_schema_extra={"example": 5.0},
        description="Promedio semanal de días con consumo de cereales",
    )
    ingreso_nivel: int = Field(
        ...,
        ge=0,
        le=5,
        json_schema_extra={"example": 3},
        description="Nivel de ingreso del hogar (escala 0 a 5)",
    )
    escolaridad_promedio: float = Field(
        ...,
        ge=0.0,
        json_schema_extra={"example": 3.0},
        description="Promedio de escolaridad de los integrantes",
    )
    total_integrantes: int = Field(
        ...,
        ge=1,
        json_schema_extra={"example": 4},
        description="Total de integrantes registrados en la cédula",
    )
    seguridad_social_jefe: bool = Field(
        ...,
        json_schema_extra={"example": False},
        description="True si el jefe de familia cuenta con seguridad social",
    )

    @field_validator("numero_habitantes")
    @classmethod
    def validate_habitants_consistency(cls, value: int, info) -> int:
        total = info.data.get("total_integrantes")
        if total is not None and value > total:
            raise ValueError("numero_habitantes no puede ser mayor que total_integrantes")
        return value


class HouseholdPredictionRequest(HouseholdBase):
    pass


class HouseholdPredictionResponse(BaseModel):
    id_familia: str
    predicted_cluster: int = Field(
        ..., description="Índice del clúster asignado por el modelo (0, 1, 2, 3)"
    )
    vulnerability_level: str = Field(
        ...,
        description="Nivel descriptivo de vulnerabilidad: 'Bajo', 'Medio', 'Alto', 'Extremo'",
    )
    variables_normalizadas: dict = Field(
        ..., description="Valores normalizados utilizados por el modelo"
    )

    model_config = ConfigDict(from_attributes=True)


class InferenceHistoryResponse(HouseholdBase):
    id: int
    predicted_cluster: int
    vulnerability_level: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ModelRetrainResponse(BaseModel):
    message: str
    status: str
    records_used: int
    silhouette_score: float
    cluster_vulnerability_mapping: dict
