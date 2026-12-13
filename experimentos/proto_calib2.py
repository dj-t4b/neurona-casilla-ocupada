# Mejoras 1 a 3 del reconocimiento de piezas por calibración (sin entrenar redes), en las 4 partidas a color.
#   base   : promedio de cada tipo en la posición inicial (lo del informe)
#   M1     : primero el color de la pieza (blanca/negra), luego el tipo solo entre las de ese color, por color de casilla
#   M1+M2  : lo mismo, pero contra las 3 piezas más parecidas (k vecinos) en vez del promedio
#   M1+M2+M3: las referencias crecen con cada posición ya registrada (calibración durante la partida)
import sys, numpy as np, chess
from PIL import Image
sys.path.insert(0, ".")
from dataset_app import posiciones
TIPOS, PX = "PNBRQK", 40
PARTIDAS = {"profesional": ["partidas/grande_2/dataset", "partidas/grande_3/dataset"],
            "escolar": ["partidas/escolar_2/dataset", "partidas/escolar_3/dataset"]}

def recortes(ruta, fen):
    im = Image.open(str(ruta).replace(".png", "_color.jpg")).resize((480, 480), Image.BILINEAR)
    g = np.asarray(im, dtype=np.float32); g = (g - g.mean((0, 1))) / g.std((0, 1))
    X, info = [], []
    for sq, p in chess.Board(fen).piece_map().items():
        f, c = 7 - chess.square_rank(sq), chess.square_file(sq)
        y0, x0 = (2 + f) * PX - 7, (2 + c) * PX - 80
        X.append(g[y0:y0 + 54:2, x0:x0 + 130:2].ravel())
        info.append((TIPOS.index(p.symbol().upper()), int(p.color), (f + c) % 2, sq))   # tipo, blanca=1, casilla oscura=1
    return np.array(X), np.array(info)

def partida(carpeta):
    out = []
    for ruta, fen, lado, mov in posiciones(carpeta):
        out.append(None if mov else recortes(ruta, fen))   # posiciones con corrección manual: no se usan
    assert out[0] is not None
    return out

def dist(A, B):
    return (A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T

def clasificar(X, Rx, Ri, metodo, k=3):
    """X: piezas a reconocer; Rx, Ri: referencias (recortes y su info). Devuelve (tipo, color) estimados."""
    D = dist(X, Rx)
    if metodo == "base":
        protos = np.stack([Rx[Ri[:, 0] == t].mean(0) for t in range(6)])
        return dist(X, protos).argmin(1), None
    # color de la pieza: prototipo blanco/negro según el color de la casilla de la referencia más parecida
    col = np.array([Ri[D[i].argmin(), 1] for i in range(len(X))]) if metodo != "M1" else None
    if metodo == "M1":
        cp = {(c, o): Rx[(Ri[:, 1] == c) & (Ri[:, 2] == o)].mean(0) for c in (0, 1) for o in (0, 1)}
    tipos, colores = [], []
    for i in range(len(X)):
        if metodo == "M1":
            o = None
            # color: el prototipo blanco/negro más cercano (de cualquier color de casilla)
            c = min(cp, key=lambda k_: ((X[i] - cp[k_]) ** 2).sum())[0]
            m = Ri[:, 1] == c
            pt = {t: Rx[m & (Ri[:, 0] == t)].mean(0) for t in range(6) if (m & (Ri[:, 0] == t)).any()}
            t = min(pt, key=lambda t_: ((X[i] - pt[t_]) ** 2).sum())
        else:
            c = col[i]; idx = np.flatnonzero(Ri[:, 1] == c)
            vec = idx[np.argsort(D[i, idx])[:k]]
            votos = np.bincount(Ri[vec, 0], minlength=6) + 1e-3 * np.bincount(Ri[idx[np.argsort(D[i, idx])[:1]], 0], minlength=6)
            t = votos.argmax()
        tipos.append(t); colores.append(c)
    return np.array(tipos), np.array(colores)

res = {}
for tablero, cs in PARTIDAS.items():
    for metodo in ("base", "M1", "M1+M2", "M1+M2+M3"):
        aciertos, col_ok, reales, preds, mov_ok = [], [], [], [], []
        for carpeta in cs:
            P = partida(carpeta)
            Rx, Ri = P[0]
            for t in range(1, len(P)):
                if P[t] is None:
                    continue
                X, info = P[t]
                m = "M1+M2" if metodo == "M1+M2+M3" else metodo
                tp, cp_ = clasificar(X, Rx, Ri, m)
                aciertos += list(tp == info[:, 0]); reales += list(info[:, 0]); preds += list(tp)
                previa = P[t - 1][1] if P[t - 1] is not None else None
                if previa is not None:   # piezas que acaban de llegar a su casilla
                    antes = {(r[3], r[0], r[1]) for r in previa}
                    nueva = np.array([(r[3], r[0], r[1]) not in antes for r in info])
                    mov_ok += list((tp == info[:, 0])[nueva])
                if cp_ is not None:
                    col_ok += list(cp_ == info[:, 1])
                if metodo == "M1+M2+M3":   # la posición ya registrada pasa a ser referencia
                    Rx, Ri = np.vstack([Rx, X]), np.vstack([Ri, info])
        reales, preds = np.array(reales), np.array(preds)
        tipo = " ".join(f"{T} {np.mean(preds[reales == i] == i):.2f}" for i, T in enumerate(TIPOS))
        extra = f" | color de pieza {np.mean(col_ok):.3f}" if col_ok else ""
        print(f"{tablero:11s} {metodo:10s} {np.mean(aciertos):.3f} | pieza recién movida {np.mean(mov_ok):.3f} (n={len(mov_ok)}) (siempre peón {np.mean(reales == 0):.3f}) | {tipo}{extra}", flush=True)
