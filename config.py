"""Configuración central del agente. Todo se puede cambiar con variables de entorno
para no tocar el código (útil en la demo y en las pruebas de estrés)."""
import os

# Dirección del servidor local de LM Studio (Developer > Local Server, puerto 1234 por defecto)
BASE_URL = os.getenv("LMSTUDIO_URL", "http://localhost:1234/v1")
API_KEY = os.getenv("LMSTUDIO_API_KEY", "lm-studio")  # LM Studio no valida la llave, pero el cliente la exige

# Identificador del modelo cargado en LM Studio. Si se deja vacío se usa el primero que reporte el servidor.
# Con el código de referencia del docente se usó "google/gemma-4-e4b".
MODELO = os.getenv("LMSTUDIO_MODEL", "")

# Hiperparámetros. Temperatura baja = respuestas más estables y menos "creativas".
TEMPERATURA = float(os.getenv("TEMPERATURA", "0.2"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1500"))  # Gemma 4 gasta tokens "razonando" antes de contestar
# Segundos que se espera la respuesta del modelo. Un equipo con poca RAM puede tardar varios minutos.
TIMEOUT = int(os.getenv("TIMEOUT", "900"))

# Cuántos mensajes anteriores se reenvían al modelo (el modelo local no guarda memoria por sí mismo)
MAX_MENSAJES_HISTORIAL = int(os.getenv("MAX_MENSAJES_HISTORIAL", "8"))

PERFILES = ["Aspirante de nuevo ingreso", "Estudiante regular", "Egresado", "Docente"]

# Frase fija con la que el agente rechaza temas ajenos al ITT. Se usa también en las pruebas
# automáticas para detectar rechazos.
FRASE_RECHAZO = "Solo puedo ayudarte con temas del Instituto Tecnológico de Tepic"

RUTA_PROMPT = os.path.join(os.path.dirname(__file__), "prompts", "system_prompt.md")
RUTA_CONOCIMIENTO = os.path.join(os.path.dirname(__file__), "conocimiento", "itt.md")

# --- RAG (recuperación de fragmentos de la base de conocimiento) ---
USAR_RAG = os.getenv("USAR_RAG", "1") == "1"   # 0 = se manda toda la base de conocimiento en el prompt
EMBEDDINGS_MODELO = os.getenv("EMBEDDINGS_MODEL", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
K_FRAGMENTOS = int(os.getenv("K_FRAGMENTOS", "4"))
# Páginas web adicionales (separadas por coma) que se suman a itt.md, p. ej. https://tepic.tecnm.mx/...
URLS_EXTRA = [u.strip() for u in os.getenv("ITT_URLS", "").split(",") if u.strip()]
