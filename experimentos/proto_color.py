# Reconocer el tipo de pieza con las fotos nuevas (a color, con 2 casillas de margen) de las 4 partidas.
# Cada prueba se hace a color y en gris (mismos recortes) para separar lo que aporta el color de lo que aporta el margen.
#   E1 mismo tablero: entreno con la 1ra partida de cada tablero, pruebo con la 2da.
#   E2 tablero nuevo: entreno con un tablero y pruebo con el otro; calibración con la posición inicial de cada partida.
# Luz: cada foto se normaliza por canal (media 0, desviación 1).
import sys, numpy as np, chess
from PIL import Image
sys.path.insert(0, ".")
from dataset_app import posiciones
import keras
TIPOS, PX = "PNBRQK", 40          # imagen 1200 -> 480: casilla de 40 px, margen de 80 px
PARTIDAS = {"profesional": ["partidas/grande_2/dataset", "partidas/grande_3/dataset"],
            "escolar": ["partidas/escolar_2/dataset", "partidas/escolar_3/dataset"]}

def recortes(carpeta, color):
    X, y, ini = [], [], []
    for k, (ruta, fen, lado, mov) in enumerate(posiciones(carpeta)):
        assert lado == "DERECHA"   # cabezas hacia la izquierda
        if mov:                    # posición con corrección manual: se omite
            continue
        im = Image.open(str(ruta).replace(".png", "_color.jpg")).resize((480, 480), Image.BILINEAR)
        g = np.asarray(im if color else im.convert("L"), dtype=np.float32)
        g = g if color else g[..., None]
        g = (g - g.mean((0, 1))) / g.std((0, 1))
        for sq, p in chess.Board(fen).piece_map().items():
            f, c = 7 - chess.square_rank(sq), chess.square_file(sq)
            y0, x0 = (2 + f) * PX - 7, (2 + c) * PX - 80   # casilla + 2 casillas hacia la cabeza + 1/4 hacia la cámara
            X.append(g[y0:y0 + 54, x0:x0 + 130]); y.append(TIPOS.index(p.symbol().upper())); ini.append(k == 0)
    return np.array(X), np.array(y), np.array(ini)

def crear(canales):
    capas = [keras.Input((54, 130, canales)), keras.layers.RandomContrast(0.3), keras.layers.RandomBrightness(0.3, value_range=(-3, 3))]
    for f in (16, 32, 64):
        capas += [keras.layers.Conv2D(f, 3, use_bias=False), keras.layers.BatchNormalization(momentum=0.9), keras.layers.ReLU(),
                  keras.layers.MaxPooling2D() if f < 64 else keras.layers.GlobalAveragePooling2D()]
    m = keras.Sequential(capas + [keras.layers.Dropout(0.3), keras.layers.Dense(6, activation="softmax")])
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

def pesos(y):
    n = np.bincount(y, minlength=6); return {i: len(y) / (6 * max(v, 1)) for i, v in enumerate(n)}

def por_tipo(p, y):
    return " ".join(f"{t} {np.mean(p[y == i] == i):.2f}" for i, t in enumerate(TIPOS) if (y == i).any())

def entrenar(X, y, seed=0):
    keras.utils.set_random_seed(seed)
    m = crear(X.shape[-1]); m.fit(X, y, epochs=30, batch_size=32, verbose=0, class_weight=pesos(y)); return m

for color in (True, False):
    modo = "COLOR" if color else "GRIS"
    D = {t: [recortes(c, color) for c in cs] for t, cs in PARTIDAS.items()}
    # E1: mismo tablero, partida nueva
    Xa = np.concatenate([D[t][0][0] for t in D]); ya = np.concatenate([D[t][0][1] for t in D])
    m = entrenar(Xa, ya)
    for t in D:
        Xb, yb, _ = D[t][1]; p = m.predict(Xb, verbose=0).argmax(1)
        print(f"[{modo}] E1 {t}: {np.mean(p == yb):.3f} (siempre peón {np.mean(yb == 0):.3f}) | {por_tipo(p, yb)}", flush=True)
    # E2: tablero nunca visto, calibrando con la posición inicial de cada partida
    for A, B in (("profesional", "escolar"), ("escolar", "profesional")):
        XA = np.concatenate([d[0] for d in D[A]]); yA = np.concatenate([d[1] for d in D[A]])
        m = entrenar(XA, yA)
        gap = next(l for l in m.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
        emb = keras.Model(m.inputs[0], gap.output)
        res = {"píxeles+prototipos": [], "directo": [], "red+prototipos": []}; yr_all = []
        for Xb, yb, ib in D[B]:
            Xi, yi, Xr, yr = Xb[ib], yb[ib], Xb[~ib], yb[~ib]; yr_all.append(yr)
            Pi, Pr = Xi.reshape(len(Xi), -1), Xr.reshape(len(Xr), -1)
            pp = np.stack([Pi[yi == k].mean(0) for k in range(6)])
            res["píxeles+prototipos"].append(np.linalg.norm(Pr[:, None] - pp[None], axis=2).argmin(1))
            res["directo"].append(m.predict(Xr, verbose=0).argmax(1))
            Ei, Er = emb.predict(Xi, verbose=0), emb.predict(Xr, verbose=0)
            pe = np.stack([Ei[yi == k].mean(0) for k in range(6)])
            res["red+prototipos"].append(np.linalg.norm(Er[:, None] - pe[None], axis=2).argmin(1))
        # ajuste fino: unas épocas más con las posiciones iniciales de B
        Xi = np.concatenate([d[0][d[2]] for d in D[B]]); yi = np.concatenate([d[1][d[2]] for d in D[B]])
        m.fit(np.repeat(Xi, 8, 0), np.repeat(yi, 8, 0), epochs=5, batch_size=32, verbose=0, class_weight=pesos(yi))
        res["ajuste fino"] = [m.predict(d[0][~d[2]], verbose=0).argmax(1) for d in D[B]]
        yr = np.concatenate(yr_all)
        txt = " | ".join(f"{k} {np.mean(np.concatenate(v) == yr):.3f}" for k, v in res.items())
        print(f"[{modo}] E2 {A} -> {B} ({len(yr)} piezas, siempre peón {np.mean(yr == 0):.3f}): {txt}", flush=True)
        mejor = max(res, key=lambda k: np.mean(np.concatenate(res[k]) == yr))
        print(f"    por tipo ({mejor}): {por_tipo(np.concatenate(res[mejor]), yr)}", flush=True)
