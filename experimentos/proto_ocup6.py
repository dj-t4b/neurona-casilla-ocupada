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

def recortes(carpeta):
    X, y = [], []
    for img, fen, lado, movidas in posiciones(carpeta):
        g = np.pad(np.asarray(Image.open(img).convert("L"), dtype=np.float32) / 255, M, mode="edge")
        ocup = ocupacion(fen)
        for de, a in movidas:
            ocup[a], ocup[de] = ocup[de], 0
        for f in range(8):
            for c in range(8):
                X.append(g[f * C:f * C + C + 2 * M, c * C:c * C + C + 2 * M][::2, ::2]); y.append(float(ocup[f, c] > 0))
    return np.array(X)[..., None].reshape(-1, 64, 60, 60, 1), np.array(y).reshape(-1, 64)

datos = {n: recortes(f"partidas/{n}/dataset") for n in {**VIEJAS, **NUEVAS}}
def parte(n, cual):   # posiciones de cada división, en orden de juego
    k = len(datos[n][0]); a, b = int(.5 * k), int(.6 * k)
    return {"tr": slice(0, a), "va": slice(a, b), "te": slice(b, k)}[cual]
def juntar(nombres, cual):
    X = np.concatenate([datos[n][0][parte(n, cual)] for n in nombres]).reshape(-1, 60, 60, 1)
    y = np.concatenate([datos[n][1][parte(n, cual)] for n in nombres]).ravel()
    return X, y

def crear_cnn():
    capas = [keras.Input((60, 60, 1)), keras.layers.RandomContrast(0.3), keras.layers.RandomBrightness(0.2, value_range=(0, 1))]
    for f in (16, 32, 64):
        capas += [keras.layers.Conv2D(f, 3, use_bias=False), keras.layers.BatchNormalization(momentum=0.9), keras.layers.ReLU()]
        capas += [keras.layers.MaxPooling2D()] if f < 64 else [keras.layers.GlobalAveragePooling2D()]
    m = keras.Sequential(capas + [keras.layers.Dropout(0.3), keras.layers.Dense(1, activation="sigmoid")])
    m.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
    return m

modelos = {}
for nombre, usadas in (("2 partidas", list(VIEJAS)), ("6 partidas", list(VIEJAS) + list(NUEVAS))):
    keras.utils.set_random_seed(0)
    m = crear_cnn()
    m.fit(*juntar(usadas, "tr"), validation_data=juntar(usadas, "va"), epochs=40, batch_size=64, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
    modelos[nombre] = m
    for grupo, ns in (("prueba partidas viejas", list(VIEJAS)), ("prueba partidas nuevas", list(NUEVAS))):
        for tablero in ("profesional", "escolar"):
            sel = [n for n in ns if {**VIEJAS, **NUEVAS}[n] == tablero]
            X, y = juntar(sel, "te")
            print(f"{nombre}: {grupo}, {tablero}: exactitud {np.mean((m.predict(X, verbose=0).ravel() >= .5) == y):.3f}", flush=True)

prob = {n: modelos["6 partidas"].predict(datos[n][0].reshape(-1, 60, 60, 1), verbose=0).reshape(-1, 64) for n in NUEVAS}
np.savez(SALIDA, **prob)
print("guardado", SALIDA)
