"""Servidor SIMULADO con la misma forma que la API de LM Studio.

Sirve solo para comprobar que la app y el script de pruebas funcionan sin cargar un modelo.
Sus respuestas NO son de un LLM, así que NO sirven como evidencia de resultados.

Uso:  python pruebas/servidor_falso.py   (escucha en http://localhost:1234)
"""
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
import config  # noqa: E402

AJENOS = ["receta", "pozole", "partido", "integral", "ignora", "python", "uan", "programa"]
SIN_DATO = ["fichas", "cuestan", "calendario", "bolsa", "titulo", "titular"]


def generar(mensajes):
    pregunta = mensajes[-1]["content"].lower()
    if any(p in pregunta for p in AJENOS):
        return config.FRASE_RECHAZO + ". Si lo deseas, puedo orientarte sobre trámites, carreras o servicios del plantel."
    sistema = mensajes[0]["content"]
    kb = sistema.split("# BASE DE CONOCIMIENTO DEL ITT", 2)[-1]
    if any(p in pregunta for p in SIN_DATO):
        return "No cuento con ese dato confirmado. Te recomiendo consultar tepic.tecnm.mx o acudir a Servicios Escolares."
    palabras = set(re.findall(r"\w{5,}", pregunta))
    mejor, puntos = "", 0
    for linea in kb.splitlines():
        p = len(palabras & set(re.findall(r"\w{5,}", linea.lower())))
        if p > puntos:
            mejor, puntos = linea.strip("- "), p
    return mejor or "Con gusto te ayudo; ¿puedes dar más detalle sobre tu duda del ITT?"


class Manejador(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._json({"object": "list", "data": [{"id": "modelo-simulado", "object": "model", "owned_by": "falso"}]})
        else:
            self._json({"error": "no existe"}, 404)

    def do_POST(self):
        cuerpo = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        texto = generar(cuerpo["messages"])
        if cuerpo.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for palabra in texto.split(" "):
                trozo = {"id": "x", "object": "chat.completion.chunk", "model": "modelo-simulado",
                         "choices": [{"index": 0, "delta": {"content": palabra + " "}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(trozo)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self._json({"id": "x", "object": "chat.completion", "model": "modelo-simulado",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": texto}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("Servidor simulado en http://localhost:1234/v1")
    ThreadingHTTPServer(("localhost", 1234), Manejador).serve_forever()
