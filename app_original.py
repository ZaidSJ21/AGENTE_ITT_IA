"""Interfaz web (Gradio) del agente de asistencia institucional del ITT.

Ejecutar:  python app.py   ->  abre http://127.0.0.1:7860
"""
import gradio as gr

import agente
import config
import rag

DESCRIPCION = (
    "Asistente virtual del **Instituto Tecnológico de Tepic**. Elige tu perfil y pregunta por "
    "trámites, carreras o servicios del plantel. Solo responde temas del ITT."
)

EJEMPLOS = [
    ["¿Qué carreras puedo estudiar en el ITT?", config.PERFILES[0], config.TEMPERATURA],
    ["¿Cómo funciona la reinscripción?", config.PERFILES[1], config.TEMPERATURA],
    ["¿Cuántos créditos complementarios debo juntar?", config.PERFILES[1], config.TEMPERATURA],
    ["¿Cómo me titulo?", config.PERFILES[2], config.TEMPERATURA],
]


def chat(mensaje, historial, perfil, temperatura):
    yield from agente.responder_stream(mensaje, historial, perfil, temperatura)


chat_ui = gr.ChatInterface(
    fn=chat,
    title="ITT-Asistente · Instituto Tecnológico de Tepic",
    description=DESCRIPCION,
    additional_inputs=[
        gr.Dropdown(config.PERFILES, value=config.PERFILES[1], label="Perfil del usuario"),
        gr.Slider(0.0, 1.0, value=config.TEMPERATURA, step=0.05, label="Temperatura (creatividad)"),
    ],
    additional_inputs_accordion=gr.Accordion("Opciones", open=True),
    examples=EJEMPLOS,
)

with gr.Blocks(title="ITT-Asistente") as demo:
    with gr.Tab("Asistente"):
        chat_ui.render()
    with gr.Tab("Fragmentos recuperados (RAG)"):
        gr.Markdown(
            "Escribe una pregunta para ver **qué fragmentos de la base de conocimiento** recupera el "
            "buscador antes de que el modelo responda (equivale al recuadro de fragmentos del código de referencia)."
        )
        q = gr.Textbox(label="Pregunta", lines=2)
        btn = gr.Button("Buscar fragmentos")
        out = gr.Textbox(label="Fragmentos recuperados", lines=18)
        btn.click(rag.mostrar, inputs=q, outputs=out)

if __name__ == "__main__":
    demo.launch()
