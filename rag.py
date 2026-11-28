"""RAG (Retrieval-Augmented Generation) del agente.

Misma tubería que el código de referencia del curso:
    documentos -> RecursiveCharacterTextSplitter -> embeddings (HuggingFace) -> Chroma -> retriever

Diferencias con el código de referencia:
  * La fuente principal es el archivo local conocimiento/itt.md (siempre disponible y controlado
    por el equipo). Opcionalmente se pueden sumar páginas web con la variable ITT_URLS
    (URLs separadas por coma), que se cargan con WebBaseLoader como en el ejemplo del docente.
  * El índice se reconstruye solo si cambia el archivo, así se puede editar la base de
    conocimiento durante los ajustes sin reiniciar la app.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import unicodedata

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

import config

os.environ.setdefault("USER_AGENT", "ITT-Asistente/1.0")


class EmbeddingsHash(Embeddings):
    """Embeddings de bolsa de palabras con hashing. SOLO para probar el código sin descargar
    el modelo de HuggingFace (EMBEDDINGS_MODEL=hash). No es parte de la solución final."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    @staticmethod
    def _tokens(texto: str) -> list[str]:
        t = unicodedata.normalize("NFD", texto.lower())
        t = "".join(c for c in t if unicodedata.category(c) != "Mn")
        return re.findall(r"[a-z0-9]{3,}", t)

    def _vec(self, texto: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in self._tokens(texto):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, textos):
        return [self._vec(t) for t in textos]

    def embed_query(self, texto):
        return self._vec(texto)


def _embeddings() -> Embeddings:
    if config.EMBEDDINGS_MODELO == "hash":
        return EmbeddingsHash()
    from langchain_huggingface import HuggingFaceEmbeddings  # import tardío: tarda en cargar torch

    return HuggingFaceEmbeddings(model_name=config.EMBEDDINGS_MODELO)


def _cargar_documentos() -> list[Document]:
    with open(config.RUTA_CONOCIMIENTO, encoding="utf-8") as f:
        texto = f.read()
    # Primero se parte por encabezados para que cada fragmento conserve su tema.
    por_seccion = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
    ).split_text(texto)
    docs: list[Document] = []
    for d in por_seccion:
        ruta = " > ".join(d.metadata[k] for k in ("h1", "h2", "h3") if k in d.metadata)
        docs.append(Document(page_content=d.page_content, metadata={"fuente": "itt.md", "seccion": ruta}))

    if config.URLS_EXTRA:
        from langchain_community.document_loaders import WebBaseLoader

        for url in config.URLS_EXTRA:
            try:
                docs.extend(WebBaseLoader(url).load())
            except Exception as e:  # una página caída no debe tirar el agente
                print(f"[rag] No se pudo cargar {url}: {e}")
    return docs


def _fragmentos() -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    frags = splitter.split_documents(_cargar_documentos())
    for fr in frags:  # si el fragmento perdió su encabezado al partirse, se le antepone
        seccion = fr.metadata.get("seccion")
        if seccion and seccion.split(" > ")[-1] not in fr.page_content:
            fr.page_content = f"[{seccion}]\n{fr.page_content}"
    return frags


_embs: Embeddings | None = None
_vs: Chroma | None = None
_firma: float | None = None
_n_fragmentos = 0


def _construir_indice() -> None:
    global _embs, _vs, _firma, _n_fragmentos
    if _embs is None:
        _embs = _embeddings()
    frags = _fragmentos()
    if _vs is not None:
        _vs.delete_collection()
    # nombre único: Chroma en memoria comparte estado entre colecciones con el mismo nombre
    _vs = Chroma.from_documents(
        documents=frags, embedding=_embs, collection_name=f"itt_{int(os.path.getmtime(config.RUTA_CONOCIMIENTO) * 1000)}"
    )
    _firma = os.path.getmtime(config.RUTA_CONOCIMIENTO)
    _n_fragmentos = len(frags)
    print(f"[rag] Índice listo: {_n_fragmentos} fragmentos")


def recuperar(pregunta: str, k: int | None = None) -> list[Document]:
    """Devuelve los k fragmentos más parecidos a la pregunta."""
    if _vs is None or _firma != os.path.getmtime(config.RUTA_CONOCIMIENTO):
        _construir_indice()
    return _vs.as_retriever(search_kwargs={"k": k or config.K_FRAGMENTOS}).invoke(pregunta)


def contexto(pregunta: str) -> str:
    """Fragmentos recuperados en un solo texto listo para ir dentro del prompt."""
    return "\n\n".join(f"--- Fragmento {i} ---\n{d.page_content}" for i, d in enumerate(recuperar(pregunta), 1))


def mostrar(pregunta: str) -> str:
    """Igual que el recuadro 'Fragmentos recuperados' del código de referencia (para la demo)."""
    if not pregunta.strip():
        return ""
    salida = ""
    for i, d in enumerate(recuperar(pregunta), 1):
        salida += f"\n\n========== Fragmento {i} · {d.metadata.get('seccion') or d.metadata.get('source', '')} ==========\n"
        salida += d.page_content[:1200]
    return salida.strip()
