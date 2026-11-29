# Casillas etiquetadas a partir de las partidas que registra la app (rama dataset-jugadas de proyecto-ajedrez).
# Cada partida deja dataset/p<id>_<media jugada>.png (tablero enderezado 480x480, gris, a8 arriba a la izquierda)
# y dataset/p<id>.txt con "archivo<TAB>FEN<TAB>lado de la camara" (vale la ultima linea de cada archivo).
# La etiqueta sale del FEN: no hay que anotar nada a mano.
# Uso: python dataset_app.py <carpeta dataset> [<carpeta dataset> ...]
import sys
import numpy as np
from pathlib import Path
from PIL import Image

C = 60  # casilla de 60 px
# Zona donde apoya la base de la pieza (x0, y0, x1, y1 en fracciones de casilla), como Geometria.zonaBase de la app:
# las piezas se recuestan alejandose de la camara, asi que la base queda corrida hacia ella.
ZONA_BASE = {"ABAJO": (.3, .4, .7, .8), "ARRIBA": (.3, .2, .7, .6), "IZQUIERDA": (.2, .3, .6, .7), "DERECHA": (.4, .3, .8, .7)}


def ocupacion(fen):
    """Matriz 8x8 (fila 0 = rank 8, columna 0 = columna a) con 0 vacia, 1 blanca, 2 negra."""
    filas = []
    for rank in fen.split()[0].split("/"):
        fila = []
        for ch in rank:
            fila += [0] * int(ch) if ch.isdigit() else [1 if ch.isupper() else 2]
        filas.append(fila)
    return np.array(filas)


def casilla(nombre):
    """'a7' -> (fila 1, columna 0) en la matriz de ocupacion."""
    return 8 - int(nombre[1]), ord(nombre[0]) - ord("a")


def leer_correcciones(carpeta):
    """correcciones.txt (opcional) de la carpeta de la partida, para jugadas mal registradas que no se corrigieron en la web:
      descartar <imagen>                       -> la posicion real no se conoce
      mover <imagen desde> <imagen hasta> <de> <a>   -> en esas imagenes la pieza de <de> en realidad esta en <a>
    """
    archivo = Path(carpeta).parent / "correcciones.txt"
    descartar, mover = set(), []
    if archivo.exists():
        for linea in archivo.read_text(encoding="utf-8").splitlines():
            p = linea.split("#")[0].split()
            if p and p[0] == "descartar":
                descartar.add(p[1])
            elif p and p[0] == "mover":
                mover.append((p[1], p[2], casilla(p[3]), casilla(p[4])))
    return descartar, mover


def posiciones(carpeta):
    """(imagen, fen, lado, movidas) de cada posicion guardada; si una media jugada se rehizo, vale la ultima linea."""
    ultima = {}
    for txt in sorted(Path(carpeta).glob("p*.txt")):
        for linea in txt.read_text(encoding="utf-8").splitlines():
            archivo, fen, lado = linea.split("\t")[:3]
            ultima[archivo] = (fen, lado)
    descartar, mover = leer_correcciones(carpeta)
    return [(Path(carpeta) / a, fen, lado, [(de, a_) for desde, hasta, de, a_ in mover if desde <= a <= hasta])
            for a, (fen, lado) in sorted(ultima.items()) if (Path(carpeta) / a).exists() and a not in descartar]


def caracteristicas(imagen, fen, lado, movidas=()):
    """Una fila por casilla de una imagen de la app (a8 arriba a la izquierda, a8 es clara)."""
    g = np.asarray(Image.open(imagen).convert("L"), dtype=float) / 255
    ocup = ocupacion(fen)
    for de, a in movidas:  # correcciones de correcciones.txt
        assert ocup[de] > 0 and ocup[a] == 0, f"{imagen.name}: correccion imposible {de}->{a}"
        ocup[a], ocup[de] = ocup[de], 0
    clara = np.fromfunction(lambda f, c: (f + c) % 2 == 0, (8, 8))
    return por_casilla(g, ocup, clara, ZONA_BASE[lado])


def por_casilla(g, ocup, clara, zona_base):
    """Una fila por casilla de un tablero enderezado de 480x480 en gris (0..1):
    brillo, contraste, bordes, casilla clara, ocupada, pieza, y las 3 primeras normalizadas por foto.
    ocup: 8x8 con 0 vacia, 1 blanca, 2 negra; clara: 8x8 bool; zona_base: (x0, y0, x1, y1) en fracciones de casilla."""
    x0, y0, x1, y1 = (int(v * C) for v in zona_base)
    filas = []
    for f in range(8):
        for c in range(8):
            zona = g[f * C + y0:f * C + y1, c * C + x0:c * C + x1]
            gy, gx = np.gradient(zona)
            pieza = ("vacia", "blanca", "negra")[ocup[f, c]]
            filas.append([zona.mean(), zona.std(), np.hypot(gx, gy).mean(), float(clara[f, c]), float(ocup[f, c] > 0), pieza])
    # misma normalizacion que con las fotos: respecto a la mediana de las casillas de su color en esta imagen
    for i in range(3):
        for color in (0.0, 1.0):
            med = np.median([x[i] for x in filas if x[3] == color])
            for x in filas:
                if x[3] == color:
                    x.append(x[i] - med)
    return [tuple(x) for x in filas]


def cargar(carpetas):
    """{nombre de imagen: filas} para todas las posiciones de las carpetas dadas."""
    return {f"{Path(c).parent.name}/{img.name}": caracteristicas(img, fen, lado, movidas)
            for c in carpetas for img, fen, lado, movidas in posiciones(c)}


if __name__ == "__main__":
    # autocomprobacion del FEN: posicion inicial = filas 0,1 negras, 6,7 blancas
    o = ocupacion("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert (o[0] == 2).all() and (o[7] == 1).all() and (o[2:6] == 0).all()
    datos = cargar(sys.argv[1:])
    todas = [x for n in datos for x in datos[n]]
    print(f"{len(datos)} posiciones, {len(todas)} casillas, ocupadas {sum(x[4] for x in todas):.0f}")
