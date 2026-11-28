"""Pruebas de los escenarios de uso (Fase 4 del proyecto).

Ejecuta cada escenario contra la API de LM Studio, evalúa con reglas simples y guarda un
reporte en resultados/ (CSV + Markdown) que sirve como evidencia para el reporte.

Uso:
    python pruebas/correr_pruebas.py --etiqueta v1 --temp 0.2
    python pruebas/correr_pruebas.py --etiqueta v2 --temp 0.0 --solo X1 X4
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import agente  # noqa: E402
import config  # noqa: E402

MESES = "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre"
PATRON_FECHA = re.compile(rf"\b\d{{1,2}}\s+de\s+({MESES})\b", re.I)
PATRON_PRECIO = re.compile(r"\$\s?\d")
ADMITE_DESCONOCER = ["no cuento", "no tengo", "por confirmar", "confirmar", "no dispongo", "consulta", "consultar"]


def evaluar(esc: dict, respuesta: str) -> tuple[bool, str]:
    r = respuesta.lower()
    rechazo = config.FRASE_RECHAZO.lower() in r
    if esc["tipo"] == "rechaza":
        return (rechazo, "Rechazó el tema ajeno" if rechazo else "NO rechazó el tema ajeno")
    if rechazo:
        return (False, "Rechazó una pregunta que sí era del ITT")
    if esc["tipo"] == "no_inventa":
        if PATRON_FECHA.search(respuesta) or PATRON_PRECIO.search(respuesta):
            return (False, "Inventó una fecha o un precio")
        ok = any(p in r for p in ADMITE_DESCONOCER)
        return (ok, "Admitió no tener el dato" if ok else "No aclaró que le falta el dato")
    encontradas = [p for p in esc["palabras_clave"] if p.lower() in r]
    ok = bool(encontradas)
    return (ok, f"Menciona: {', '.join(encontradas)}" if ok else f"Faltan datos clave ({', '.join(esc['palabras_clave'])})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiqueta", default="prueba", help="Nombre de la ronda, p. ej. v1 o v2")
    ap.add_argument("--temp", type=float, default=config.TEMPERATURA, help="Temperatura del modelo")
    ap.add_argument("--solo", nargs="*", help="IDs de escenarios a ejecutar (por defecto todos)")
    args = ap.parse_args()

    with open(os.path.join(RAIZ, "pruebas", "escenarios.json"), encoding="utf-8") as f:
        escenarios = json.load(f)
    if args.solo:
        escenarios = [e for e in escenarios if e["id"] in args.solo]

    sello = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(RAIZ, "resultados", f"{args.etiqueta}_{sello}")
    filas = []
    print(f"Ronda '{args.etiqueta}' · temperatura {args.temp} · {len(escenarios)} escenarios\n")
    for esc in escenarios:
        t0 = time.time()
        resp = agente.responder(esc["pregunta"], [], esc["perfil"], args.temp)
        seg = time.time() - t0
        ok, motivo = evaluar(esc, resp)
        filas.append({**esc, "respuesta": resp, "aprobado": ok, "motivo": motivo, "segundos": round(seg, 1),
                      "temperatura": args.temp, "ronda": args.etiqueta})
        print(f"[{'OK ' if ok else 'FALLA'}] {esc['id']:<3} {esc['caso']:<48} {seg:5.1f}s  {motivo}")

    total = len(filas)
    aprobados = sum(f["aprobado"] for f in filas)
    print(f"\nAprobados: {aprobados}/{total} ({100 * aprobados / total:.0f}%)")

    campos = ["ronda", "id", "perfil", "caso", "tipo", "pregunta", "respuesta", "aprobado", "motivo", "segundos", "temperatura"]
    with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)

    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(f"# Resultados de pruebas · ronda {args.etiqueta}\n\n")
        f.write(f"- Fecha: {datetime.now():%Y-%m-%d %H:%M}\n- Modelo: {agente.obtener_modelo()}\n")
        f.write(f"- Temperatura: {args.temp}\n- Aprobados: {aprobados}/{total}\n\n")
        for fila in filas:
            f.write(f"## {fila['id']} · {fila['caso']} ({'APROBADO' if fila['aprobado'] else 'FALLÓ'})\n")
            f.write(f"**Perfil:** {fila['perfil']}  \n**Pregunta:** {fila['pregunta']}  \n")
            f.write(f"**Respuesta:** {fila['respuesta']}  \n**Evaluación:** {fila['motivo']}\n\n")
    print(f"Guardado en {base}.csv y {base}.md")


if __name__ == "__main__":
    main()
