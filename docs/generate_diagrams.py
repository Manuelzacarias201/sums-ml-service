import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def create_architecture_diagram():
    # Set up figure and axis
    fig, ax = plt.subplots(figsize=(14, 8), dpi=300)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Color palette (Modern Teal/Blue/Gray Theme)
    c_client = '#3498db'      # Blue for Clients
    c_gateway = '#9b59b6'     # Purple for Gateway
    c_fastapi = '#2ecc71'     # Green for FastAPI
    c_engine = '#1abc9c'      # Teal for ML Engine
    c_db = '#f39c12'          # Orange for SQLite Database
    c_text = '#2c3e50'
    c_bg = '#f8f9fa'
    
    # Background card
    rect_bg = patches.FancyBboxPatch((0.2, 0.2), 15.6, 9.6, boxstyle="round,pad=0.2", facecolor=c_bg, edgecolor='#bdc3c7', linewidth=1)
    ax.add_patch(rect_bg)
    
    # Title
    ax.text(8, 9.3, 'SUMS: Arquitectura del Microservicio de Machine Learning No Supervisado', 
            fontsize=16, fontweight='bold', color=c_text, ha='center')
    
    # Helper to draw boxes
    def draw_box(x, y, w, h, color, title, subtitle="", items=[]):
        # Card
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15", facecolor=color, edgecolor='none', alpha=0.95)
        ax.add_patch(rect)
        # Title
        ax.text(x + w/2, y + h - 0.35, title, fontsize=11, fontweight='bold', color='white', ha='center')
        # Subtitle
        if subtitle:
            ax.text(x + w/2, y + h - 0.65, subtitle, fontsize=8.5, style='italic', color='white', ha='center', alpha=0.9)
        # Bullets
        y_offset = y + h - 1.1
        for item in items:
            ax.text(x + 0.3, y_offset, f"• {item}", fontsize=8, color='white', fontweight='medium')
            y_offset -= 0.3
            
    # --- Column 1: CLIENTES ---
    draw_box(0.5, 5.0, 3.2, 2.5, c_client, "App Móvil Flutter", "Offline-First", 
             ["Captura de Cédula IMSS", "Almacenamiento Local (SQLite)", "Sincronización Asíncrona"])
             
    draw_box(0.5, 1.5, 3.2, 2.5, c_client, "Dashboard Web", "React / Angular", 
             ["Visualización de Datos", "Mapas de Calor", "Control Epidemiológico"])
             
    # --- Column 2: API GATEWAY ---
    draw_box(4.8, 3.25, 3.2, 3.0, c_gateway, "API Gateway / Backend", "Node.js (Express)", 
             ["Enrutamiento de Peticiones", "Autenticación & JWT", "Anonimización de Datos", "Servicios Operativos"])
             
    # --- Column 3: MICROSERVICIO DE IA (FASTAPI) ---
    # Enclosing container for FastAPI
    rect_container = patches.FancyBboxPatch((9.2, 0.8), 6.2, 7.2, boxstyle="round,pad=0.2", facecolor='white', edgecolor='#95a5a6', linewidth=1.5, linestyle='--')
    ax.add_patch(rect_container)
    ax.text(12.3, 7.8, "Microservicio de IA (Python FastAPI)", fontsize=12, fontweight='bold', color=c_text, ha='center')
    
    # Internal components of AI Microservice
    draw_box(9.5, 4.8, 2.5, 2.3, c_fastapi, "Endpoints API REST", "FastAPI / Uvicorn", 
             ["POST /api/v1/predict", "GET /api/v1/history", "POST /api/v1/retrain", "GET /docs (Swagger)"])
             
    draw_box(12.6, 4.8, 2.5, 2.3, c_engine, "Motor de ML", "scikit-learn / joblib", 
             ["Carga model/scaler", "Preprocesamiento (Z-Score)", "Agrupamiento (K-Means)", "Re-entrenamiento Online"])
             
    draw_box(11.0, 1.3, 2.8, 2.2, c_db, "Base de Datos Local", "SQLite / SQLAlchemy", 
             ["Historial de Inferencia", "Parámetros Socio-sanitarios", "Clúster Asignado", "Nivel de Vulnerabilidad"])

    # --- Draw Connection Arrows ---
    arrow_style = dict(arrowstyle="->", lw=2, color=c_text)
    
    # Flutter Mobile -> API Gateway
    ax.annotate("", xy=(4.7, 5.0), xytext=(3.8, 5.8), arrowprops=dict(arrowstyle="->", lw=1.5, color=c_text, connectionstyle="arc3,rad=-0.15"))
    ax.text(4.25, 5.6, "1. POST JSON", fontsize=7, color=c_text, ha='center', rotation=-20)
    
    # API Gateway -> Flutter (Response)
    ax.annotate("", xy=(3.8, 5.5), xytext=(4.7, 4.7), arrowprops=dict(arrowstyle="->", lw=1.5, color='#7f8c8d', connectionstyle="arc3,rad=-0.15"))
    
    # Dashboard Web -> API Gateway
    ax.annotate("", xy=(4.7, 4.2), xytext=(3.8, 3.2), arrowprops=dict(arrowstyle="->", lw=1.5, color=c_text, connectionstyle="arc3,rad=0.15"))
    ax.text(4.25, 3.4, "4. GET Historial", fontsize=7, color=c_text, ha='center', rotation=20)
    
    # API Gateway -> FastAPI Predict
    ax.annotate("", xy=(9.4, 5.8), xytext=(8.1, 5.0), arrowprops=dict(arrowstyle="->", lw=1.8, color=c_text, connectionstyle="arc3,rad=-0.15"))
    ax.text(8.75, 5.6, "2. /predict", fontsize=8, fontweight='bold', color=c_text, ha='center')
    
    # FastAPI Predict -> API Gateway (Response)
    ax.annotate("", xy=(8.1, 4.6), xytext=(9.4, 5.2), arrowprops=dict(arrowstyle="->", lw=1.5, color='#7f8c8d', connectionstyle="arc3,rad=-0.15"))
    
    # API Gateway -> FastAPI History
    ax.annotate("", xy=(9.4, 5.0), xytext=(8.1, 4.8), arrowprops=dict(arrowstyle="->", lw=1.8, color=c_text))
    ax.text(8.75, 5.05, "5. /history", fontsize=8, fontweight='bold', color=c_text, ha='center')
    
    # Endpoints -> ML Engine (Predict / Scale)
    ax.annotate("", xy=(12.5, 6.2), xytext=(12.1, 6.2), arrowprops=dict(arrowstyle="<->", lw=1.5, color=c_text))
    
    # Endpoints -> SQLite DB (Save Inference)
    ax.annotate("", xy=(11.5, 3.6), xytext=(11.0, 4.7), arrowprops=dict(arrowstyle="->", lw=1.5, color=c_text, connectionstyle="arc3,rad=0.1"))
    ax.text(11.0, 4.1, "3. Guardar", fontsize=7.5, color=c_text, ha='right')
    
    # SQLite DB -> Endpoints (Read History)
    ax.annotate("", xy=(10.7, 4.7), xytext=(11.2, 3.6), arrowprops=dict(arrowstyle="->", lw=1.5, color=c_text, connectionstyle="arc3,rad=0.1"))
    
    # SQLite DB -> ML Engine (Retrain data)
    ax.annotate("", xy=(13.2, 4.7), xytext=(12.8, 3.6), arrowprops=dict(arrowstyle="->", lw=1.5, color=c_text, connectionstyle="arc3,rad=-0.1"))
    ax.text(13.3, 4.1, "6. Re-entrenar", fontsize=7.5, color=c_text, ha='left')
    
    # Save diagrams in docs directory
    docs_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(docs_dir, exist_ok=True)
    
    plt.savefig(os.path.join(docs_dir, 'architecture_diagram.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(docs_dir, 'architecture_diagram.svg'), format='svg', bbox_inches='tight')
    plt.savefig(os.path.join(docs_dir, 'architecture_diagram.pdf'), format='pdf', bbox_inches='tight')
    plt.close()
    print("Architecture diagrams (PNG, SVG, PDF) generated successfully.")

if __name__ == "__main__":
    create_architecture_diagram()
