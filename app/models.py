from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String

from app.database import Base


class InferenceHistory(Base):
    __tablename__ = "inference_history"

    id = Column(Integer, primary_key=True, index=True)
    id_familia = Column(String, index=True, nullable=False)

    material_techo = Column(String, nullable=False)
    material_paredes = Column(String, nullable=False)
    material_piso = Column(String, nullable=False)
    manejo_excretas = Column(String, nullable=False)
    numero_cuartos = Column(Integer, nullable=False)
    numero_habitantes = Column(Integer, nullable=False)
    personas_por_cuarto = Column(Float, nullable=False)
    agua_entubada = Column(Boolean, nullable=False)
    energia_electrica = Column(Boolean, nullable=False)
    cocina_con_lena = Column(Boolean, nullable=False)
    cocina_ubicacion = Column(String, nullable=False)
    red_alcantarillado = Column(Boolean, nullable=False)
    fosa_septica = Column(Boolean, nullable=False)
    count_enfermedades_cronicas = Column(Integer, nullable=False)
    count_toxicomanias = Column(Integer, nullable=False)
    vacunacion_completa = Column(Boolean, nullable=False)
    avg_dias_proteina = Column(Float, nullable=False)
    avg_dias_frutas_verduras = Column(Float, nullable=False)
    avg_dias_cereales = Column(Float, nullable=False)
    ingreso_nivel = Column(Integer, nullable=False)
    escolaridad_promedio = Column(Float, nullable=False)
    total_integrantes = Column(Integer, nullable=False)
    seguridad_social_jefe = Column(Boolean, nullable=False)

    predicted_cluster = Column(Integer, nullable=False)
    vulnerability_level = Column(String, nullable=False)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )
