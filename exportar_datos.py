# Junta todas las casillas en un solo CSV para el notebook (que asi corre en Colab sin las imagenes):
# - las 15 fotos en posicion inicial (2 tableros, iluminacion variada), etiquetadas por la posicion inicial;
# - las partidas registradas con la app (piezas en todo el tablero), etiquetadas por el FEN.
# Las fotos se llevan al mismo formato que la app: 480x480 en gris y suavizadas, asi las entradas se miden igual.
# Uso: python exportar_datos.py  -> datos_casillas.csv
import csv
from pathlib import Path
import numpy as np
from PIL import ImageFilter
from recortar_casillas import ESQUINAS, enderezar
from dataset_app import posiciones, caracteristicas, por_casilla

AQUI = Path(__file__).parent
# Partidas de la app: carpeta -> tablero
PARTIDAS = {"grande_1": "profesional", "escolar_1": "escolar"}


def foto(nombre):
    """Casillas de una foto en posicion inicial. Filas de la imagen = columnas a..h, columnas = filas 1..8;
    la camara esta abajo (lado de la columna h), a1 es oscura."""
    g = enderezar(nombre).convert("L").resize((480, 480)).filter(ImageFilter.GaussianBlur(1.1))  # como la app
    g = np.asarray(g, dtype=float) / 255
    ocup = np.array([[1 if r < 2 else 2 if r > 5 else 0 for r in range(8)] for _ in range(8)])
    clara = np.fromfunction(lambda f, r: (f + r) % 2 == 1, (8, 8))
    return por_casilla(g, ocup, clara, (.3, .4, .7, .8))  # zona de la base con la camara abajo


filas = []
for nombre in ESQUINAS:
    tablero = "escolar" if nombre.startswith("escolar") else "profesional"
    filas += [("foto inicial", tablero, nombre, i) + x for i, x in enumerate(foto(nombre))]
for carpeta, tablero in PARTIDAS.items():
    d = AQUI / "partidas" / carpeta / "dataset"
    if not d.exists():
        continue
    for img, fen, lado, movidas in posiciones(d):
        filas += [("partida", tablero, f"{carpeta}/{img.name}", i) + x for i, x in enumerate(caracteristicas(img, fen, lado, movidas))]

columnas = ["origen", "tablero", "imagen", "casilla", "brillo", "contraste", "bordes", "clara", "ocupada", "pieza",
            "brillo_rel", "contraste_rel", "bordes_rel"]
with open(AQUI / "datos_casillas.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(columnas)
    for x in filas:
        w.writerow([round(v, 5) if isinstance(v, float) else v for v in x])
print(f"{len(filas)} casillas -> datos_casillas.csv")
for origen in ("foto inicial", "partida"):
    for tablero in ("profesional", "escolar"):
        n = [x for x in filas if x[0] == origen and x[1] == tablero]
        if n:
            print(f"  {origen:12s} {tablero:11s}: {len(n) // 64} imagenes, {len(n)} casillas")
