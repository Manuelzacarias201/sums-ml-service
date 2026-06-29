# Documentación Técnica de la API: SUMS ML Microservice

Este documento detalla las especificaciones de la API REST expuesta por el microservicio de Machine Learning No Supervisado para el **Sistema Unidad Médica de Suchiapa (SUMS)**.

---

## 1. Información General
- **Framework:** FastAPI (Python 3.14+)
- **Servidor ASGI:** Uvicorn
- **Base de Datos:** SQLite con SQLAlchemy (ORM)
- **Puerto por Defecto:** `8000`
- **CORS:** Habilitado para todos los orígenes (`*`)
- **Documentación Interactiva (Swagger UI):** Disponible en `/docs` al iniciar el servidor.

---

## 2. Endpoints de la API

### 2.1 Health Check y Metadatos
Verifica la disponibilidad del servicio y el estado de carga del modelo de clustering.

- **URL:** `/`
- **Método:** `GET`
- **Autenticación:** No requerida
- **Respuesta Exitosa (200 OK):**
  ```json
  {
    "project": "SUMS - Sistema Unidad Médica de Suchiapa",
    "service": "Microservicio de IA y Minería de Datos",
    "status": "Healthy",
    "version": "1.0.0",
    "model_metadata": {
      "algorithm": "K-Means Clustering",
      "k_clusters": 4,
      "vulnerability_levels": [
        "Bajo",
        "Medio",
        "Alto",
        "Extremo"
      ],
      "model_ready": true
    }
  }
  ```

---

### 2.2 Clasificación de Vulnerabilidad (Inferencia)
Recibe la información de un hogar, calcula el clúster de vulnerabilidad, almacena el resultado en la base de datos de forma anónima y devuelve la clasificación.

- **URL:** `/api/v1/predict`
- **Método:** `POST`
- **Cuerpo de la Petición (JSON):** variables limpias de la Cédula de Microdiagnóstico (sin PII ni etiquetas objetivo).

  | Campo | Tipo | Requerido | Descripción |
  | :--- | :--- | :---: | :--- |
  | `id_familia` | `str` | Sí | Identificador anonimizado del hogar |
  | `material_techo` | `str` | Sí | `Concreto o cemento`, `Lámina`, `Madera` |
  | `material_paredes` | `str` | Sí | `Concreto o cemento`, `Lámina`, `Madera` |
  | `material_piso` | `str` | Sí | `Concreto o cemento`, `Tierra`, `Madera` |
  | `manejo_excretas` | `str` | Sí | `WC`, `Al ras de suelo`, `Letrina` |
  | `numero_cuartos` | `int` | Sí | Número de cuartos ($\ge 1$) |
  | `numero_habitantes` | `int` | Sí | Personas en la vivienda ($\ge 1$) |
  | `personas_por_cuarto` | `float` | Sí | Relación personas/cuarto ($\ge 0$) |
  | `agua_entubada` | `bool` | Sí | Acceso a agua entubada |
  | `energia_electrica` | `bool` | Sí | Acceso a energía eléctrica |
  | `cocina_con_lena` | `bool` | Sí | Cocina con leña/carbón |
  | `cocina_ubicacion` | `str` | Sí | `dentro_del_dormitorio` o `fuera_del_dormitorio` |
  | `red_alcantarillado` | `bool` | Sí | Conexión a red de alcantarillado |
  | `fosa_septica` | `bool` | Sí | Cuenta con fosa séptica |
  | `count_enfermedades_cronicas` | `int` | Sí | Integrantes con enfermedades crónicas ($\ge 0$) |
  | `count_toxicomanias` | `int` | Sí | Integrantes con toxicomanías ($\ge 0$) |
  | `vacunacion_completa` | `bool` | Sí | Esquema de vacunación completo |
  | `avg_dias_proteina` | `float` | Sí | Días/semana con proteína ($0$–$7$) |
  | `avg_dias_frutas_verduras` | `float` | Sí | Días/semana con frutas/verduras ($0$–$7$) |
  | `avg_dias_cereales` | `float` | Sí | Días/semana con cereales ($0$–$7$) |
  | `ingreso_nivel` | `int` | Sí | Nivel de ingreso ($0$–$5$) |
  | `escolaridad_promedio` | `float` | Sí | Promedio de escolaridad ($\ge 0$) |
  | `total_integrantes` | `int` | Sí | Total de integrantes ($\ge 1$) |
  | `seguridad_social_jefe` | `bool` | Sí | Jefe de familia con seguridad social |

- **Ejemplo de Petición:**
  ```json
  {
    "id_familia": "FAM-9842",
    "material_techo": "Concreto o cemento",
    "material_paredes": "Madera",
    "material_piso": "Concreto o cemento",
    "manejo_excretas": "WC",
    "numero_cuartos": 2,
    "numero_habitantes": 2,
    "personas_por_cuarto": 1.0,
    "agua_entubada": true,
    "energia_electrica": true,
    "cocina_con_lena": false,
    "cocina_ubicacion": "dentro_del_dormitorio",
    "red_alcantarillado": true,
    "fosa_septica": false,
    "count_enfermedades_cronicas": 1,
    "count_toxicomanias": 1,
    "vacunacion_completa": false,
    "avg_dias_proteina": 3.0,
    "avg_dias_frutas_verduras": 4.0,
    "avg_dias_cereales": 2.5,
    "ingreso_nivel": 2,
    "escolaridad_promedio": 2.5,
    "total_integrantes": 2,
    "seguridad_social_jefe": false
  }
  ```

- **Respuesta Exitosa (201 Created):**
  ```json
  {
    "id_familia": "FAM-9842",
    "predicted_cluster": 1,
    "vulnerability_level": "Medio",
    "variables_normalizadas": {
      "personas_por_cuarto": -0.42,
      "ingreso_nivel": -0.15,
      "agua_entubada": 0.83
    }
  }
  ```

- **Respuestas de Error:**
  - `422 Unprocessable Entity`: Datos inválidos o faltantes (por ejemplo, `rezago_vacunacion` fuera de $[0.0, 1.0]$ o valores no binarios).
  - `503 Service Unavailable`: Si el modelo de ML no se ha inicializado correctamente.

---

### 2.3 Historial de Inferencias
Obtiene los registros históricos almacenados en la base de datos local SQLite. Útil para poblar tableros epidemiológicos comunitarios.

- **URL:** `/api/v1/history`
- **Método:** `GET`
- **Parámetros de Consulta (Query Params):**
  - `limit`: Límite de registros a retornar (por defecto 50, rango 1-500).
  - `offset`: Desplazamiento para paginación (por defecto 0).
- **Respuesta Exitosa (200 OK):**
  ```json
  [
    {
      "id_familia": "FAM-9842",
      "integrantes": 5,
      "hacinamiento_ratio": 2.5,
      "piso_tierra": 0,
      "techo_lamina_carton": 1,
      "cocina_lena": 1,
      "sin_agua_entubada": 0,
      "ingreso_mensual": 4500.0,
      "rezago_vacunacion": 0.2,
      "id": 1,
      "predicted_cluster": 1,
      "vulnerability_level": "Medio",
      "created_at": "2026-06-25T23:54:12"
    }
  ]
  ```

---

### 2.4 Re-entrenamiento del Modelo
Re-entrena dinámicamente el modelo K-Means y el Standard Scaler utilizando todos los datos guardados en el historial de inferencias. Actualiza los archivos en disco y reinicializa el servicio sin necesidad de reiniciar el servidor.

- **URL:** `/api/v1/retrain`
- **Método:** `POST`
- **Requisito:** Debe haber al menos **15 registros** guardados en el historial de la base de datos.
- **Respuesta Exitosa (200 OK):**
  ```json
  {
    "message": "El modelo se ha re-entrenado y actualizado correctamente con datos históricos reales.",
    "status": "success",
    "records_used": 28,
    "silhouette_score": 0.38410294719,
    "cluster_vulnerability_mapping": {
      "0": "Bajo",
      "1": "Medio",
      "2": "Alto",
      "3": "Extremo"
    }
  }
  ```
- **Respuestas de Error:**
  - `400 Bad Request`: Si hay menos de 15 registros en el historial.

---

## 3. Instrucciones de Despliegue y Ejecución Local

1. **Instalar Dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Entrenar Modelo Inicial (Baseline):**
   ```bash
   python app/ml/train_baseline.py
   ```
3. **Ejecutar el Servidor:**
   ```bash
   python run.py
   ```
4. **Acceder a la Documentación Interactiva:**
   Abra en su navegador la URL: `http://localhost:8000/docs`.
