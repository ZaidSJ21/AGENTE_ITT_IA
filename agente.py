"""Lógica del agente: recupera fragmentos (RAG), arma el prompt, llama a LM Studio y devuelve la respuesta.

LM Studio expone un servidor compatible con OpenAI (POST /v1/chat/completions), por eso usamos
`ChatOpenAI` de LangChain (igual que el código de referencia) apuntando a localhost en lugar de la nube.
"""
from __future__ import annotations

from typing import Iterator

from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APITimeoutError, OpenAI

import config
import rag

_cliente = OpenAI(base_url=config.BASE_URL, api_key=config.API_KEY, timeout=config.TIMEOUT)
_modelo_cache: str | None = None


def _leer(ruta: str) -> str:
    with open(ruta, encoding="utf-8") as f:
        return f.read().strip()


def construir_system(perfil: str, pregunta: str = "") -> str:
    """System prompt + perfil del usuario + conocimiento del ITT. Con RAG solo se incluyen los
    fragmentos más parecidos a la pregunta; sin RAG (USAR_RAG=0) se incluye toda la base.
    Los archivos se releen en cada llamada para poder editarlos sin reiniciar la app."""
    prompt = _leer(config.RUTA_PROMPT)
    kb = rag.contexto(pregunta) if (config.USAR_RAG and pregunta) else _leer(config.RUTA_CONOCIMIENTO)
    return (
        f"{prompt}\n\n# PERFIL DEL USUARIO\n{perfil}\n\n"
        f"# BASE DE CONOCIMIENTO DEL ITT\n{kb}"
    )


def obtener_modelo() -> str:
    """Devuelve el modelo configurado o el primero que reporte LM Studio."""
    global _modelo_cache
    if config.MODELO:
        return config.MODELO
    if _modelo_cache is None:
        modelos = _cliente.models.list().data
        if not modelos:
            raise RuntimeError("LM Studio no tiene ningún modelo cargado.")
        _modelo_cache = modelos[0].id
    return _modelo_cache


def _texto(contenido) -> str:
    """Gradio puede entregar el contenido como str o como lista de partes."""
    if isinstance(contenido, str):
        return contenido
    if isinstance(contenido, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in contenido)
    return str(contenido)


def _consulta_rag(mensaje: str, historial: list[dict]) -> str:
    """Un mensaje corto de seguimiento ("¿y cuánto cuesta?") no dice de qué se habla; se le suma la
    pregunta anterior del usuario para que la búsqueda tenga contexto."""
    if len(mensaje) < 40:
        previos = [_texto(t["content"]) for t in (historial or []) if t.get("role") == "user"]
        if previos:
            return f"{previos[-1]} {mensaje}"
    return mensaje


def armar_mensajes(mensaje: str, historial: list[dict], perfil: str) -> list[dict]:
    mensajes = [{"role": "system", "content": construir_system(perfil, _consulta_rag(mensaje, historial))}]
    for turno in (historial or [])[-config.MAX_MENSAJES_HISTORIAL:]:
        if turno.get("role") in ("user", "assistant"):
            mensajes.append({"role": turno["role"], "content": _texto(turno["content"])})
    mensajes.append({"role": "user", "content": mensaje})
    return mensajes


MSG_TIMEOUT = (
    "LM Studio recibió la pregunta pero tardó más de {s} segundos en responder. El equipo puede estar "
    "corto de memoria: cierra otros programas, usa un modelo más pequeño o sube TIMEOUT."
)

MSG_VACIA = (
    "El modelo terminó sin escribir una respuesta. Gemma 4 \"razona\" antes de contestar y ese pensamiento "
    "gasta tokens: sube MAX_TOKENS (por ejemplo a 1500) o desactiva «Enable Thinking» en los ajustes del "
    "modelo en LM Studio."
)

MSG_SIN_CONEXION = (
    "No pude conectarme con LM Studio en {url}. Verifica que el servidor local esté iniciado "
    "(pestaña Developer > Start Server) y que haya un modelo cargado."
)


def _llm(temperatura: float) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=config.BASE_URL,
        api_key=config.API_KEY,
        model=obtener_modelo(),
        temperature=temperatura,
        top_p=config.TOP_P,
        max_tokens=config.MAX_TOKENS,
        timeout=config.TIMEOUT,
        max_retries=0,
    )


def responder(
    mensaje: str,
    historial: list[dict] | None = None,
    perfil: str = config.PERFILES[1],
    temperatura: float = config.TEMPERATURA,
) -> str:
    """Respuesta completa (sin streaming). La usa el script de pruebas."""
    try:
        r = _llm(temperatura).invoke(armar_mensajes(mensaje, historial or [], perfil))
        return _texto(r.content).strip() or MSG_VACIA
    except APITimeoutError:
        return MSG_TIMEOUT.format(s=config.TIMEOUT)
    except APIConnectionError:
        return MSG_SIN_CONEXION.format(url=config.BASE_URL)


def responder_stream(
    mensaje: str,
    historial: list[dict] | None = None,
    perfil: str = config.PERFILES[1],
    temperatura: float = config.TEMPERATURA,
) -> Iterator[str]:
    """Genera la respuesta acumulada token por token (para que la interfaz la muestre en vivo)."""
    try:
        acumulado = ""
        for trozo in _llm(temperatura).stream(armar_mensajes(mensaje, historial or [], perfil)):
            acumulado += _texto(trozo.content)
            if acumulado:
                yield acumulado
        if not acumulado.strip():
            yield MSG_VACIA
    except APITimeoutError:
        yield MSG_TIMEOUT.format(s=config.TIMEOUT)
    except APIConnectionError:
        yield MSG_SIN_CONEXION.format(url=config.BASE_URL)
