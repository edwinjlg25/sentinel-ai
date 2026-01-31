# Sentinel-IA (Agente) + Performance-IA (Sub-agente)

Aplicación de escritorio (CustomTkinter) que integra un **Agente Principal** (heurística tipo antivirus) y un **Sub-agente** (optimización de rendimiento) usando **Gemini** vía la SDK **`google-genai`**.

## Requisitos

- Python 3.10+ recomendado

## Instalación

1) Crear y activar un entorno virtual:

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

2) Instalar dependencias:

pip install -r requirements.txt

3) Configurar variables de entorno:

- Coloca tu API Key en `GEMINI_API_KEY`

## Ejecución

python main.py

## Qué hace cada modo

### Security Agent (Sentinel-IA)

- Recolecta procesos activos con `psutil` (nombre, PID, ruta, usuario).
- Envía la lista al modelo para detectar **anomalías** y clasificar riesgo en:

- Bajo
- Medio
- Alto

### Optimizer Sub-agent (Performance-IA)

- Recolecta métricas del sistema (CPU %, RAM).
- El modelo sugiere acciones inmediatas para mejorar fluidez.

## Notas importantes

- La app usa **multihilo** para que las llamadas a Gemini no congelen la UI.

## Solución de problemas

- Si ves errores de API Key:
  - Verifica que `GEMINI_API_KEY` esté definido en `.env`.
- Si no aparecen rutas o usuario en algunos procesos:
  - Puede ser por permisos del sistema; el código lo maneja de forma segura.
