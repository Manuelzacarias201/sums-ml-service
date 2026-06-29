# Registro de Errores y Soluciones: SUMS ML Microservice

Este documento registra los errores y advertencias (warnings) detectados durante el desarrollo del microservicio de Machine Learning no supervisado para el proyecto **SUMS**, detallando sus causas y las soluciones implementadas de nivel Senior.

---

## 1. Errores Críticos Detectados y Solucionados

### 1.1 Error de Enmascaramiento de Código HTTP en `/retrain` (Error 500 en lugar de 400)
- **Síntoma:** Durante las pruebas unitarias con `pytest`, el test de re-entrenamiento con datos insuficientes (`test_retrain_insufficient_data`) fallaba esperando un código `400 Bad Request` pero recibiendo un `500 Internal Server Error`.
- **Causa:** En `app/main.py`, la validación de la cantidad de registros (`len(records) < 15`) lanzaba una excepción `HTTPException(status_code=400)`. Sin embargo, el bloque de excepción genérico `except Exception as e` que estaba al final atrapaba también a `HTTPException` (ya que esta hereda de `Exception` en Python) y la re-empaquetaba como un error 500 genérico.
- **Solución:** Se añadió un bloque de captura específico para `HTTPException` antes del bloque de captura genérico, para simplemente re-lanzar la excepción HTTP original sin alterarla:
  ```python
  except HTTPException as e:
      raise e
  except ValueError as e:
      raise HTTPException(status_code=400, detail=str(e))
  except Exception as e:
      raise HTTPException(status_code=500, detail="...")
  ```

### 1.2 Error de Linter/IDE: "No se ha podido resolver la importación" (reportMissingImports / E0401)
- **Síntoma:** El IDE (VS Code) marcaba en rojo las importaciones de `fastapi`, `sqlalchemy`, `sklearn` y `seaborn` como no resueltas.
- **Causa:** Por defecto, los editores de código utilizan el intérprete de Python global del sistema, el cual no tiene instalados los paquetes instalados de forma aislada dentro de nuestro entorno virtual local `venv.nosync/`.
- **Solución:** Se creó el archivo de configuración de espacio de trabajo **`.vscode/settings.json`** en la raíz del proyecto para indicarle a VS Code que debe usar el intérprete del entorno virtual local para resolver todos los paquetes automáticamente:
  ```json
  {
    "python.defaultInterpreterPath": "${workspaceFolder}/venv.nosync/bin/python",
    "python.analysis.extraPaths": ["${workspaceFolder}"]
  }
  ```

---

## 2. Advertencias de Depreciación y Estilo (Lints) Solucionadas

### 2.1 Advertencia de Nombres de Características en `StandardScaler` y `KMeans`
- **Síntoma:** `UserWarning: X does not have valid feature names, but StandardScaler was fitted with feature names`.
- **Causa:** El preprocesamiento del modelo en `train_baseline.py` entrena el escalador y el modelo de K-Means utilizando un DataFrame de Pandas (el cual tiene nombres de columnas como características). Durante la inferencia en `app/ml/model.py`, se pasaba un arreglo de NumPy puro (`np.array`) sin nombres de columnas a los métodos `.transform()` y `.predict()`.
- **Solución:** Se re-estructuró la lógica de inferencia para convertir el diccionario de entrada a un DataFrame de Pandas estructurado con los nombres de características correspondientes antes de llamar a las transformaciones del modelo:
  ```python
  features_df = pd.DataFrame([household_data])[FEATURES]
  scaled_features = self.scaler.transform(features_df)[0]
  cluster_index = int(self.model.predict(features_df)[0])
  ```
  Asimismo, en los scripts de entrenamiento, se envolvió la matriz escalada de NumPy en un DataFrame antes de llamar al ajuste de K-Means (`kmeans.fit_predict(X_scaled_df)`).

### 2.2 Advertencias de Depreciación en Pydantic V2
- **Síntoma:** Múltiples advertencias del tipo `PydanticDeprecatedSince20` referentes al uso de la clase interna `Config` y al parámetro `example` en la declaración de campos `Field`.
- **Causa:** El código utilizaba sintaxis heredada de Pydantic V1 (`class Config: from_attributes = True` y `Field(..., example=...)`), la cual está marcada como obsoleta en la versión V2 utilizada por FastAPI.
- **Solución:** Se migraron los esquemas en `app/schemas.py` para cumplir con las directrices de Pydantic V2:
  *   Se reemplazaron las clases `Config` por el uso de `model_config = ConfigDict(from_attributes=True)`.
  *   Se migró el parámetro de ejemplo `example` dentro del diccionario `json_schema_extra={"example": ...}`.

### 2.3 Advertencia de SQLAlchemy 2.0 por `declarative_base()`
- **Síntoma:** `MovedIn20Warning: The declarative_base() function is now available as sqlalchemy.orm.declarative_base()`.
- **Causa:** Se importaba el constructor de bases declarativas desde la ruta antigua de SQLAlchemy `sqlalchemy.ext.declarative`.
- **Solución:** Se modificó la importación en `app/database.py` para usar la ubicación oficial recomendada en SQLAlchemy 2.0:
  ```python
  from sqlalchemy.orm import sessionmaker, declarative_base
  ```

### 2.4 Advertencia por el uso de `datetime.utcnow()`
- **Síntoma:** `DeprecationWarning: datetime.datetime.utcnow() is deprecated and scheduled for removal`.
- **Causa:** En `app/models.py`, el valor por defecto de la columna `created_at` llamaba a `datetime.utcnow()`, el cual está marcado como obsoleto a partir de Python 3.12, favoreciendo objetos datetime que declaren la zona horaria de forma explicita.
- **Solución:** Se reemplazó por una expresión lambda que obtiene la fecha actual en zona horaria UTC de forma correcta y la formatea de manera compatible con el motor de persistencia de SQLite:
  ```python
  from datetime import datetime, timezone
  created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
  ```

### 2.5 Advertencias de Estilo PEP 8 (Pylint) en `app/main.py`
- **Importaciones sin usar (`W0611`):** Se eliminaron `Dict` y `Any` de `typing`, así como el módulo `os`, ya que no se estaban utilizando activamente en `app/main.py`.
- **Orden de importaciones incorrecto (`C0411`):** Se agruparon los módulos de la librería estándar, módulos de terceros y módulos locales siguiendo la especificación oficial de PEP 8.
- **Redefinición de nombres (`W0621`):** El parámetro `app` dentro de la función de ciclo de vida `lifespan` colisionaba con la variable global `app`. Se renombró a `fastapi_app` y se le dio uso imprimiendo una bitácora de arranque para corregir también el argumento sin usar (`W0613`).
- **Líneas demasiado largas (`C0301`) y espacios finales (`C0303`):** Se ajustaron todos los márgenes de línea para no sobrepasar los 100 caracteres y se limpiaron los espacios al final de las líneas.
- **Raise missing from (`W0707`):** Se agregó la cláusula `from e` en cada relanzamiento de excepción HTTP para no perder el rastreo del error subyacente.

---

## 3. Estado de Salud y Estabilidad Actual
- **Tests Exitosos:** 6/6 tests pasando sin fallos.
- **Código Fuente Limpio:** 0 advertencias generadas por el código de la aplicación.
- **Base de Datos Estable:** Persistencia SQLite completamente funcional con transacciones seguras.
