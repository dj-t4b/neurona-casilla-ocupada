# Red de casilla ocupada (la del notebook) entrenada con 2 partidas frente a 6, misma división cronológica 50/10/40.
# Guarda las probabilidades de ocupación del modelo de 6 partidas para combinarlas después con la pieza.
import sys, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, ".")
from dataset_app import posiciones, ocupacion
import keras
C, M = 60, 30
VIEJAS = {"grande_1": "profesional", "escolar_1": "escolar"}
NUEVAS = {"grande_2": "profesional", "grande_3": "profesional", "escolar_2": "escolar", "escolar_3": "escolar"}
SALIDA = sys.argv[1]

import collections
def limpias(carpeta, pos):   # False si el png se corrigió en la web (más de una línea en el registro)
    cnt = collections.Counter()
    for txt in Path(carpeta).glob("p*.txt"):
        cnt.update(l.split("\t")[0] for l in txt.read_text(encoding="utf-8").split("\n") if l.strip())
    return np.array([cnt[p[0].name] == 1 for p in pos])

def recortes(carpeta):
    X, y = [], []
    pos = posiciones(carpeta)
    for img, fen, lado, movidas in pos:
        g = np.pad(np.asarray(Image.open(img).convert("L"), dtype=np.float32) / 255, M, mode="edge")
        ocup = ocupacion(fen)
        for de, a in movidas:
            ocup[a], ocup[de] = ocup[de], 0
        for f in range(8):
            for c in range(8):
                X.append(g[f * C:f * C + C + 2 * M, c * C:c * C + C + 2 * M][::2, ::2]); y.append(float(ocup[f, c] > 0))
    return np.array(X)[..., None].reshape(-1, 64, 60, 60, 1), np.array(y).reshape(-1, 64), limpias(carpeta, pos)

datos = {n: recortes(f"partidas/{n}/dataset") for n in {**VIEJAS, **NUEVAS}}
def parte(n, cual):   # posiciones de cada división, en orden de juego
    k = len(datos[n][0]); a, b = int(.5 * k), int(.6 * k)
    return {"tr": slice(0, a), "va": slice(a, b), "te": slice(b, k)}[cual]
def juntar(nombres, cual, solo_limpias):
    sel = lambda n: np.flatnonzero(datos[n][2][parte(n, cual)] | (not solo_limpias)) + parte(n, cual).start
    X = np.concatenate([datos[n][0][sel(n)] for n in nombres]).reshape(-1, 60, 60, 1)
    y = np.concatenate([datos[n][1][sel(n)] for n in nombres]).ravel()
    return X, y
for n in datos:
    print(f"{n}: {len(datos[n][2])} posiciones, {(~datos[n][2]).sum()} corregidas en la web")

def crear_cnn():
    capas = [keras.Input((60, 60, 1)), keras.layers.RandomContrast(0.3), keras.layers.RandomBrightness(0.2, value_range=(0, 1))]
    for f in (16, 32, 64):
        capas += [keras.layers.Conv2D(f, 3, use_bias=False), keras.layers.BatchNormalization(momentum=0.9), keras.layers.ReLU()]
        capas += [keras.layers.MaxPooling2D()] if f < 64 else [keras.layers.GlobalAveragePooling2D()]
    m = keras.Sequential(capas + [keras.layers.Dropout(0.3), keras.layers.Dense(1, activation="sigmoid")])
    m.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
    return m

modelos = {}
TODAS = list(VIEJAS) + list(NUEVAS)
for nombre, usadas, limpio in (("2 partidas", list(VIEJAS), False), ("6 partidas", TODAS, False), ("6 partidas sin corregidas", TODAS, True)):
    keras.utils.set_random_seed(0)
    m = crear_cnn()
    m.fit(*juntar(usadas, "tr", limpio), validation_data=juntar(usadas, "va", limpio), epochs=40, batch_size=64, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
    modelos[nombre] = m
    for grupo, ns in (("prueba partidas viejas", list(VIEJAS)), ("prueba partidas nuevas", list(NUEVAS))):
        for tablero in ("profesional", "escolar"):
            sel = [n for n in ns if {**VIEJAS, **NUEVAS}[n] == tablero]
            X, y = juntar(sel, "te", True)   # siempre se prueba con posiciones limpias
            p = m.predict(X, verbose=0).ravel()
            print(f"{nombre}: {grupo}, {tablero}: exactitud {np.mean((p >= .5) == y):.4f} ({int(((p >= .5) != y).sum())} casillas mal de {len(y)})", flush=True)

prob = {n: modelos["6 partidas sin corregidas"].predict(datos[n][0].reshape(-1, 60, 60, 1), verbose=0).reshape(-1, 64) for n in NUEVAS}
np.savez(SALIDA, **prob)
print("guardado", SALIDA)
