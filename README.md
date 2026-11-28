# ITT-Asistente · Agente web de asistencia institucional (Instituto Tecnológico de Tepic)

Chatbot que corre con un modelo de lenguaje **local** (LM Studio), recuperación de información con **RAG** (LangChain + Chroma + embeddings multilingües de HuggingFace) y una interfaz web en **Gradio**. Sigue la estructura del código de referencia del curso (`finale.py`).
Atiende a cuatro perfiles (aspirantes, estudiantes regulares, egresados y docentes) y solo responde
información del ITT.

## Estructura
| Archivo | Para qué sirve |
|---|---|
| `app.py` | Interfaz web (Gradio) |
| `agente.py` | Lógica: recupera fragmentos, arma el prompt y llama a LM Studio (`ChatOpenAI`) |
| `rag.py` | RAG: divide `itt.md` en fragmentos, los vectoriza y los guarda en Chroma |
| `config.py` | URL, modelo y parámetros (temperatura, top_p, max_tokens, RAG) |
| `prompts/system_prompt.md` | System prompt (personalidad y reglas) |
| `conocimiento/itt.md` | Base de conocimiento del ITT que el agente puede usar |
| `pruebas/escenarios.json` | Casos de uso por perfil y pruebas de estrés |
| `pruebas/correr_pruebas.py` | Ejecuta los escenarios y guarda evidencia en `resultados/` |
| `pruebas/servidor_falso.py` | Simula LM Studio para probar el código sin modelo (no es evidencia) |

## 1. Preparar LM Studio
1. Instala LM Studio (lmstudio.ai).
2. En *Discover* descarga el modelo del código de referencia, `google/gemma-4-e4b`, o cualquier modelo instruct que entienda español. Alternativas según tu equipo:
   - 16 GB de RAM o GPU con 8 GB: `Qwen2.5-7B-Instruct` (GGUF, cuantización Q4_K_M).
   - 8 GB de RAM: `Qwen2.5-3B-Instruct` o `Llama-3.2-3B-Instruct`.
3. Carga el modelo y en la pestaña **Developer** pulsa **Start Server** (puerto 1234 por defecto).
4. Prueba la conexión: abre `http://localhost:1234/v1/models` en el navegador; debe listar el modelo en JSON.

## 2. Instalar y ejecutar
```bash
python -m venv .venv
.venv\Scripts\activate          # en Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python app.py                    # abre http://127.0.0.1:7860
```
La primera vez descarga el modelo de embeddings (`paraphrase-multilingual-mpnet-base-v2`), por lo que necesita internet; después funciona sin conexión.
Variables opcionales: `LMSTUDIO_URL`, `LMSTUDIO_MODEL`, `TEMPERATURA`, `MAX_TOKENS`, `K_FRAGMENTOS`, `USAR_RAG` (0 = manda toda la base en el prompt, útil para comparar con y sin RAG), `ITT_URLS` (páginas web extra, separadas por coma).
Si `LMSTUDIO_MODEL` está vacío se usa el modelo que tengas cargado.

## 3. Pruebas y ajuste (Fase 4)
```bash
python pruebas/correr_pruebas.py --etiqueta v1 --temp 0.2
# ajusta prompts/system_prompt.md según las fallas y vuelve a correr:
python pruebas/correr_pruebas.py --etiqueta v2 --temp 0.2
```
Cada ronda genera `resultados/<etiqueta>_<fecha>.csv` y `.md` con pregunta, respuesta y evaluación.
Para comparar temperaturas, repite con `--temp 0.0`, `--temp 0.5` y `--temp 0.9`.

## 4. Antes de la demo
Revisa `conocimiento/itt.md`: todo lo marcado **POR CONFIRMAR** debe completarse con datos oficiales
(convocatoria vigente, calendario escolar, requisitos de reinscripción y titulación). Mientras
no estén, el agente responde que no cuenta con el dato, que es el comportamiento correcto.

## 5. Comparar con y sin RAG
```bash
python pruebas/correr_pruebas.py --etiqueta con_rag --temp 0.2
set USAR_RAG=0        # Linux/Mac: export USAR_RAG=0
python pruebas/correr_pruebas.py --etiqueta sin_rag --temp 0.2
```
En la pestaña **Fragmentos recuperados (RAG)** de la app se ve qué fragmentos encontró el buscador para cada pregunta.
`requirements_curso.txt` es el listado de versiones que mandó el docente.
