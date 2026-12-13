# Prueba preliminar: ¿el largo de la silueta (vista de costado) distingue el tipo de pieza?
# Para cada jugada sin captura, la diferencia entre la foto de antes y la de después aísla la silueta de la pieza que se
# movió, en su casilla de origen (desaparece) y en la de destino (aparece). El fondo del tablero se cancela solo.
# Uso: python alturas.py  -> escribe alturas.csv y muestra un resumen
import csv
import numpy as np
import chess
from PIL import Image, ImageFilter
from dataset_app import posiciones

C = 60
CARPETAS = {"profesional": "partidas/grande_1/dataset", "escolar": "partidas/escolar_1/dataset"}
# Hacia dónde se estira la silueta en el tablero enderezado (lejos de la cámara): +1 = hacia la derecha de la imagen
ALEJA = {"DERECHA": -1, "IZQUIERDA": +1}


def gris(ruta):
    return np.asarray(Image.open(ruta).convert("L").filter(ImageFilter.GaussianBlur(2)), dtype=float) / 255


def largo(dif, f, c, sentido, umbral=0.10, hueco=6):
    """Largo (px) de la silueta que nace en la casilla (f, c): desde el centro de la casilla hasta el último punto
    donde la diferencia supera el umbral, avanzando en el sentido que se aleja de la cámara. Tolera huecos de
    hasta `hueco` px (pieza negra sobre casilla oscura: la diferencia baja un tramo)."""
    perfil = dif[f * C + 15:f * C + 45].mean(0)   # banda central de la fila
    x0 = x = c * C + C // 2
    ultimo, sin_borde = x0, 0
    while 0 <= x + sentido < 480 and sin_borde <= hueco:
        x += sentido
        if perfil[x] > umbral:
            ultimo, sin_borde = x, 0
        else:
            sin_borde += 1
    if ultimo in (0, 479) or ultimo == x0:
        return None   # la silueta se sale del tablero, o no hubo diferencia: no se puede medir
    return abs(ultimo - x0)


def atras_libre(antes, despues, sq, sentido, n=3):
    """Las n casillas detrás de sq (lejos de la cámara) están vacías antes y después: nada más ensucia la silueta."""
    for k in range(1, n + 1):
        col = chess.square_file(sq) + sentido * k
        if 0 <= col < 8:
            s2 = chess.square(col, chess.square_rank(sq))
            if antes.piece_at(s2) or despues.piece_at(s2):
                return False
    return True


def jugada_entre(antes, fen1):
    """La jugada legal que lleva de la posición `antes` a la de fen1, o None si no hay una sola jugada que lo haga."""
    destino = chess.Board(fen1).board_fen()
    for m in antes.legal_moves:
        antes.push(m); igual = antes.board_fen() == destino; antes.pop()
        if igual:
            return m


def medir():
    filas = []
    for tablero, carpeta in CARPETAS.items():
        pos = posiciones(carpeta)
        for (img0, fen0, lado, mov0), (img1, fen1, _, mov1) in zip(pos, pos[1:]):
            if mov0 or mov1 or lado not in ALEJA:
                continue
            antes = chess.Board(fen0)
            jugada = jugada_entre(antes, fen1)
            if jugada is None or antes.is_capture(jugada) or antes.is_castling(jugada) or jugada.promotion:
                continue
            pieza = antes.piece_at(jugada.from_square)
            despues = chess.Board(fen1)
            dif = np.abs(gris(img1) - gris(img0))
            for sq, momento in ((jugada.from_square, "origen"), (jugada.to_square, "destino")):
                f, c = 7 - chess.square_rank(sq), chess.square_file(sq)
                if chess.square_rank(jugada.from_square) == chess.square_rank(jugada.to_square):
                    continue   # origen y destino en la misma fila: las siluetas se pisan
                sentido = ALEJA[lado]
                if not atras_libre(antes, despues, sq, sentido):
                    continue
                distancia = (7 - c) if sentido < 0 else c   # casillas desde el borde cercano a la cámara
                L = largo(dif, f, c, sentido)
                if L is not None:
                    filas.append(dict(tablero=tablero, imagen=img1.name, pieza=pieza.symbol().upper(),
                                      color="blanca" if pieza.color else "negra", momento=momento,
                                      fila=f, columna=c, distancia=distancia, largo=L))
    return filas


if __name__ == "__main__":
    filas = medir()
    with open("alturas.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    import pandas as pd
    d = pd.DataFrame(filas)
    print(len(d), "mediciones utilizables\n")
    # Perspectiva: la silueta crece con la distancia a la cámara, largo ~ altura * (distancia + d0).
    # d0 (el borde cercano no está justo bajo la cámara) se elige para que cada tipo de pieza varíe lo menos posible.
    def dispersion(d0):
        r = d.largo / (d.distancia + d0)
        return sum(g.var() * len(g) for _, g in r.groupby([d.tablero, d.pieza]) if len(g) > 1)
    d0 = min(np.arange(0.5, 15, 0.5), key=dispersion)
    d["altura_rel"] = d.largo / (d.distancia + d0)
    print(f"corrección de perspectiva: largo / (distancia + {d0})\n")
    print(d.groupby(["tablero", "pieza"]).altura_rel.agg(["count", "mean", "std"]).round(1), "\n")
    # Clasificador de prueba: el tipo de pieza con la altura media más cercana (sin contar la medición que se clasifica)
    grupo = {"P": "peón", "N": "menor o torre", "B": "menor o torre", "R": "menor o torre", "Q": "dama", "K": "rey"}
    d["clase"] = d.pieza.map(grupo)
    aciertos = []
    for i, fila in d.iterrows():
        resto = d[(d.index != i) & (d.tablero == fila.tablero)]
        medias = resto.groupby("clase").altura_rel.mean()
        aciertos.append(medias.sub(fila.altura_rel).abs().idxmin() == fila.clase)
    d["acierto"] = aciertos
    print("acierto dejando una afuera, por clase:")
    print(d.groupby(["tablero", "clase"]).acierto.agg(["count", "mean"]).round(2))
    print(f"\ntotal {d.acierto.mean():.2f}; al azar con la clase más frecuente: "
          f"{d.groupby('tablero').clase.agg(lambda c: c.value_counts().iloc[0]).sum() / len(d):.2f}")
