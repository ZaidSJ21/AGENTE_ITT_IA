"""Interfaz web (Gradio) del agente de asistencia institucional del ITT.

Ejecutar:  python app.py   ->  abre http://127.0.0.1:7860
El diseño (colores, tipografía, tarjetas) vive en TEMA y CSS; la lógica del chat no cambia.
"""
import gradio as gr

import agente
import config
import rag

EJEMPLOS = [
    ["¿Qué carreras puedo estudiar en el ITT?", config.PERFILES[0], config.TEMPERATURA],
    ["¿Cómo funciona la reinscripción?", config.PERFILES[1], config.TEMPERATURA],
    ["¿Cuántos créditos complementarios debo juntar?", config.PERFILES[1], config.TEMPERATURA],
    ["¿Cuántas horas dura el servicio social?", config.PERFILES[1], config.TEMPERATURA],
    ["¿Cómo me titulo?", config.PERFILES[2], config.TEMPERATURA],
]

ENCABEZADO = """
<div class="encabezado">
  <div class="insignia">ITT</div>
  <div>
    <h1>ITT-Asistente</h1>
    <p>Instituto Tecnológico de Tepic · Orientación sobre trámites, carreras y servicios</p>
  </div>
</div>
"""

PIE = (
    "<p class='pie'>Las respuestas se basan en la información cargada del ITT y pueden estar incompletas. "
    "Confirma fechas, costos y requisitos en tepic.tecnm.mx.</p>"
)

AZUL = gr.themes.Color(
    c50="#EEF2FA", c100="#DCE4F3", c200="#B9C9E6", c300="#8FA7D3", c400="#5C77A6", c500="#3A5A94",
    c600="#254579", c700="#14305F", c800="#102852", c900="#0C1F40", c950="#081530",
)

TEMA = gr.themes.Base(
    primary_hue=AZUL,
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#F2F4F9",
    button_primary_background_fill="#14305F",
    button_primary_background_fill_hover="#102852",
    button_primary_text_color="#FFFFFF",
)

CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; padding: 0 !important; }
.encabezado { display: flex; align-items: center; gap: 20px; background: #14305F;
  border-bottom: 4px solid #E0A93B; padding: 20px 32px; border-radius: 0 0 16px 16px; margin-bottom: 8px; }
.encabezado h1 { margin: 0; font-family: 'Space Grotesk', 'Inter', sans-serif; font-size: 28px;
  line-height: 1.15; color: #FFFFFF; }
.encabezado p { margin: 4px 0 0; font-size: 15px; color: #D5DDEE; }
.insignia { width: 52px; height: 52px; border-radius: 12px; background: #FFFFFF; color: #14305F;
  display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 20px;
  font-family: 'Space Grotesk', 'Inter', sans-serif; flex: none; }
.tarjeta { background: #FFFFFF !important; border: 1px solid #DCE1EC !important;
  border-radius: 16px !important; padding: 8px !important; }
button.selected, .tab-nav button.selected, [role="tab"][aria-selected="true"] { color: #14305F !important; }
[role="tab"][aria-selected="true"] { border-bottom: 3px solid #E0A93B !important; font-weight: 600; }
.pie { font-size: 13px; line-height: 1.5; color: #4A5568; padding: 8px 32px 24px; }
"""


def chat(mensaje, historial, perfil, temperatura):
    yield from agente.responder_stream(mensaje, historial, perfil, temperatura)


with gr.Blocks(title="ITT-Asistente") as demo:
    gr.HTML(ENCABEZADO)
    with gr.Tabs():
        with gr.Tab("Asistente"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=280):
                    with gr.Group(elem_classes="tarjeta"):
                        perfil = gr.Radio(config.PERFILES, value=config.PERFILES[1], label="Tu perfil")
                    with gr.Group(elem_classes="tarjeta"):
                        temperatura = gr.Slider(
                            0.0, 1.0, value=config.TEMPERATURA, step=0.05, label="Temperatura",
                            info="Más baja = respuestas más estables y precisas",
                        )
                with gr.Column(scale=3, min_width=480):
                    gr.ChatInterface(
                        fn=chat,
                        chatbot=gr.Chatbot(
                            height=520,
                            placeholder="Pregunta sobre trámites, carreras o servicios del ITT. Solo respondo temas del ITT.",
                        ),
                        textbox=gr.Textbox(placeholder="Escribe tu pregunta sobre el ITT…", show_label=False),
                        additional_inputs=[perfil, temperatura],
                        examples=EJEMPLOS,
                    )
        with gr.Tab("Fragmentos recuperados (RAG)"):
            gr.Markdown(
                "Escribe una pregunta para ver **qué fragmentos de la base de conocimiento** recupera el "
                "buscador antes de que el modelo responda."
            )
            q = gr.Textbox(label="Pregunta", lines=2)
            btn = gr.Button("Buscar fragmentos", variant="primary")
            out = gr.Textbox(label="Fragmentos recuperados", lines=18)
            btn.click(rag.mostrar, inputs=q, outputs=out)
    gr.HTML(PIE)

if __name__ == "__main__":
    demo.launch(theme=TEMA, css=CSS)
