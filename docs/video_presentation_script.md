# Guion y Guía para el Video Demostrativo (5 a 10 Minutos)

Esta guía estructura el video demostrativo requerido para el entregable. El video debe explicar el funcionamiento del microservicio y cómo se integrará posteriormente con la aplicación móvil del proyecto **SUMS**.

---

## ⏱️ Estructura de Tiempos y Secciones

### 1. Introducción y Contexto del Proyecto (1:30 min)
*   **Slide/Pantalla:** Presentación del equipo (Manuel Hernández, Rodrigo Vázquez, Francisco Zúñiga) y logotipo del proyecto **SUMS (Sistema Unidad Médica de Suchiapa)**.
*   **Hablar sobre:**
    *   La problemática en la Unidad Médica de Suchiapa: levantamiento físico en papel de la Cédula de Microdiagnóstico Familiar del IMSS-BIENESTAR.
    *   La propuesta de valor de **SUMS**: Digitalización Offline-First combinada con inteligencia epidemiológica comunitaria a través de minería de datos.
    *   Por qué elegimos un enfoque **no supervisado (clustering K-Means)**: para agrupar hogares en base a su nivel de vulnerabilidad socio-sanitaria de forma objetiva y automatizada, sin reglas arbitrarias.

---

### 2. Metodología de Machine Learning (2:00 min)
*   **Slide/Pantalla:** Mostrar el Jupyter Notebook `Entrenamiento_Modelo_No_Supervisado.ipynb` abierto en VS Code o navegador.
*   **Demostrar y explicar:**
    *   **Variables analizadas:** Mostrar las variables (integrantes, hacinamiento, piso, techo, cocina de leña, falta de agua entubada, ingresos, rezago de vacunas).
    *   **Preprocesamiento:** Explicar brevemente la importancia del escalado estándar ($Z$-Score) antes de usar K-Means.
    *   **Selección de K:** Mostrar el gráfico del **Método del Codo (Elbow Method)** y el de **Coeficiente de Silueta** ($K=4$).
    *   **Perfilado de Clústeres:** Explicar cómo funciona el *Vulnerability Score* que ordena los clústeres dinámicamente y mostrar las estadísticas resultantes (la tabla con perfiles de vulnerabilidad Baja, Media, Alta y Extrema).
    *   **Visualizaciones:** Mostrar el gráfico de dispersión de PCA o Ingreso vs Vacunación.

---

### 3. Demostración en Vivo del Microservicio (3:00 min)
*   **Slide/Pantalla:** Grabación de pantalla de la terminal encendiendo el servidor (`python run.py`) y abriendo la interfaz interactiva de Swagger UI en `http://localhost:8000/docs`.
*   **Demostrar en vivo:**
    *   **Endpoint `/` (Health Check):** Ejecutarlo para mostrar que el estado es "Healthy" y que el modelo está listo.
    *   **Endpoint `/api/v1/predict` (Inferencia):**
        *   Hacer una petición exitosa con un hogar de *baja vulnerabilidad* (ingreso alto, sin variables habitacionales en 1, vacunación completa) y mostrar la respuesta JSON (Clúster asignado + nivel "Bajo").
        *   Hacer una petición con un hogar de *extrema vulnerabilidad* (hacinamiento, leña, ingresos bajos, rezago vacunal) y mostrar la respuesta JSON (nivel "Extremo").
        *   Probar ingresar datos inválidos (p. ej. `piso_tierra` = 3 o `rezago_vacunacion` = 1.5) para mostrar el control de errores automático de FastAPI/Pydantic (Error 422).
    *   **Endpoint `/api/v1/history` (Historial):** Mostrar que las inferencias enviadas anteriormente quedaron almacenadas correctamente en la base de datos local SQLite.
    *   **Endpoint `/api/v1/retrain` (Re-entrenamiento):** Explicar que el modelo puede actualizarse en caliente conforme ingresan más datos reales de Suchiapa, adaptando los centroides al contexto local de manera automática.

---

### 4. Integración Móvil y Conclusiones (1:30 min)
*   **Slide/Pantalla:** Mostrar el diagrama de arquitectura `docs/architecture_diagram.png`.
*   **Hablar sobre:**
    *   Cómo el encuestador en campo capturará la encuesta en Suchiapa sin internet usando la App Móvil Flutter (guardándola localmente en SQLite/Room).
    *   Cuando el encuestador recupere señal, la app móvil se sincronizará con el API Gateway en Node.js, y este a su vez enviará los datos anonimizados a nuestro microservicio de FastAPI para obtener la vulnerabilidad oficial.
    *   La vulnerabilidad resultante se guardará en PostgreSQL y se actualizará en la aplicación móvil, alertando al personal de salud en Suchiapa en tiempo real.
    *   Enfatizar el cumplimiento de las reglas de seguridad de datos de salud (anonimización estricta).
*   **Cierre:** Agradecer la atención.

---

## 💡 Consejos de Grabación
*   **Audio:** Utilicen un micrófono claro y graben en un espacio sin eco ni ruido de fondo.
*   **Ritmo:** Hablen con naturalidad y seguridad. Recuerden que este entregable constituye un hito crítico de su proyecto final.
*   **Equipo:** Pueden dividirse las secciones: un integrante presenta el contexto y ML (secciones 1 y 2), otro demuestra la API y las pruebas (sección 3) y el tercero explica la arquitectura e integración (sección 4).
