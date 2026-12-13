# Arma cnn_casilla_ocupada.ipynb (3er parcial, para Colab) a partir de las celdas de abajo.
# Uso: python armar_notebook_3p.py, y despues .venv\Scripts\python.exe ejecutar_notebook.py cnn_casilla_ocupada.ipynb
import json
from pathlib import Path

CELDAS = []


def md(texto):
    CELDAS.append(("markdown", texto.strip("\n")))


def py(codigo):
    CELDAS.append(("code", codigo.strip("\n")))


md(r"""
# De una neurona a una red convolucional: ¿la casilla está ocupada?

**Proyecto del 3er parcial, Redes Neuronales (SIS-415).** Continúa el proyecto del 2do parcial.

**Problema planteado.** Para digitalizar una partida de ajedrez con la cámara de un celular, primero hay que saber qué
casillas tienen pieza. En el 2do parcial lo resolví con **una neurona** y 4 entradas que calculé a mano (brillo,
contraste, bordes y color de la casilla). Llegó a 0,87 de exactitud y se equivocaba sobre todo cuando la pieza vecina se
recuesta sobre la casilla. Ahora la entrada es **la imagen de la casilla**, y una **red convolucional (CNN)** aprende
sola qué mirar.

**Datos.** Son las 2 partidas registradas con la app de mi proyecto de grado, una en un tablero profesional y otra en uno
escolar. Por cada jugada, la app guarda el tablero enderezado (480×480 píxeles, en gris) y la posición en notación FEN,
de donde sale la etiqueta de las 64 casillas. Uso la misma división que en el 2do parcial, para que la comparación sea
justa. En la sección 8 se suman 4 partidas más, registradas después.

> En Colab conviene activar la GPU: *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU*. Sin GPU también
> funciona, pero el entrenamiento tarda unos minutos más.
""")

py(r"""
import os, subprocess
from pathlib import Path
# En Colab: descarga los datos (imágenes de las partidas y CSV del 2do parcial) del repositorio del proyecto.
if not Path("datos_casillas.csv").exists():
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/dj-t4b/neurona-casilla-ocupada.git"], check=True)
    os.chdir("neurona-casilla-ocupada")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from PIL import Image
from dataset_app import posiciones, ocupacion   # lectura de las partidas y del FEN (2do parcial)

keras.utils.set_random_seed(0)
print("TensorFlow", tf.__version__)
""")

md(r"""
## 1. Entradas definidas

La entrada de la red es **la imagen de la casilla con un poco de contexto**: la casilla (60×60 píxeles) más media casilla
alrededor, es decir, una ventana de 120×120 reducida a **60×60 píxeles en gris** (valores de 0 a 1).

¿Por qué con contexto? Con la cámara de costado, cada pieza se ve tumbada: la base queda en su casilla y la silueta se
estira hacia las casillas de atrás. Para decidir si una mancha oscura es **una pieza propia** o **la silueta de la
vecina**, la red tiene que ver un poco alrededor.
""")

py(r"""
C, M = 60, 30   # lado de la casilla y margen de contexto, en píxeles

def recortes(carpeta):
    # Una ventana por casilla de cada posición guardada, con su etiqueta (1 = ocupada) y la imagen de origen
    X, y, imagen = [], [], []
    for img, fen, lado, movidas in posiciones(carpeta):
        g = np.pad(np.asarray(Image.open(img).convert("L"), dtype=np.float32) / 255, M, mode="edge")
        ocup = ocupacion(fen)
        for de, a in movidas:   # jugadas mal registradas, corregidas en correcciones.txt
            ocup[a], ocup[de] = ocup[de], 0
        for f in range(8):
            for c in range(8):
                X.append(g[f * C:f * C + C + 2 * M, c * C:c * C + C + 2 * M][::2, ::2])
                y.append(float(ocup[f, c] > 0))
                imagen.append(f"{Path(carpeta).parent.name}/{img.name}")
    return np.array(X)[..., None], np.array(y), np.array(imagen)

partidas = {"profesional": recortes("partidas/grande_1/dataset"), "escolar": recortes("partidas/escolar_1/dataset")}
for tablero, (X, y, imagen) in partidas.items():
    print(f"{tablero}: {len(set(imagen))} posiciones, {len(y)} casillas, {y.mean():.0%} ocupadas")

fig, ax = plt.subplots(2, 8, figsize=(12, 3.4))
X, y, _ = partidas["profesional"]
for a, i in zip(ax.flat, np.random.default_rng(1).choice(len(y), 16, replace=False)):
    a.imshow(X[i, ..., 0], cmap="gray", vmin=0, vmax=1); a.set_title("ocupada" if y[i] else "vacía", fontsize=9); a.axis("off")
plt.suptitle("Entradas de la red: la casilla al centro, con media casilla de contexto"); plt.tight_layout(); plt.show()
""")

md(r"""
**División de los datos (igual que en el 2do parcial).** Cada partida se divide **en el orden en que se jugó**: el primer
50 % de las posiciones para entrenamiento, el 10 % siguiente para validación y el último 40 % para prueba. Si mezclara al
azar, dos posiciones casi iguales caerían una en entrenamiento y otra en prueba, y el resultado saldría inflado.
""")

py(r"""
def dividir(X, y, imagen):
    orden = list(dict.fromkeys(imagen)); n = len(orden)
    grupos = orden[:int(.5 * n)], orden[int(.5 * n):int(.6 * n)], orden[int(.6 * n):]
    return [(X[np.isin(imagen, g)], y[np.isin(imagen, g)], set(g)) for g in grupos]

partes = {t: dividir(*d) for t, d in partidas.items()}
def juntar(k):   # k = 0 entrenamiento, 1 validación, 2 prueba
    return (np.concatenate([partes[t][k][0] for t in partes]), np.concatenate([partes[t][k][1] for t in partes]),
            set().union(*(partes[t][k][2] for t in partes)))
(Xtr, ytr, img_tr), (Xva, yva, img_va), (Xte, yte, img_te) = juntar(0), juntar(1), juntar(2)
print(f"casillas: {len(ytr)} entrenamiento, {len(yva)} validación, {len(yte)} prueba")
""")

md(r"""
## 2. Línea base: la neurona del 2do parcial

Para comparar, entreno de nuevo **una neurona** (una capa `Dense` con 1 salida y sigmoide) con las 4 entradas calculadas a
mano, sobre **las mismas posiciones** de entrenamiento y prueba.
""")

py(r"""
datos = pd.read_csv("datos_casillas.csv")
ENTRADAS = ["brillo_rel", "contraste_rel", "bordes_rel", "clara"]
def xy(imagenes):
    d = datos[datos.imagen.isin(imagenes)]
    return d[ENTRADAS].values, d.ocupada.values

(Ftr, ftr), (Fva, fva), (Fte, fte) = xy(img_tr), xy(img_va), xy(img_te)
media, desv = Ftr.mean(0), Ftr.std(0)
neurona = keras.Sequential([keras.Input((4,)), keras.layers.Dense(1, activation="sigmoid")])
neurona.compile(keras.optimizers.Adam(0.05), "binary_crossentropy", metrics=["accuracy"])
neurona.fit((Ftr - media) / desv, ftr, epochs=100, batch_size=256, verbose=0)
exactitud_neurona = neurona.evaluate((Fte - media) / desv, fte, verbose=0)[1]
print(f"Una neurona, 4 entradas a mano ({neurona.count_params()} parámetros): exactitud en prueba {exactitud_neurona:.3f}")
""")

md(r"""
## 3. La red convolucional: pesos, bias y funciones de activación

Una **convolución** desliza un filtro pequeño (3×3) por toda la imagen. En cada posición calcula lo mismo que una
neurona, **z = Σ wᵢ·xᵢ + b**, pero con los **mismos 9 pesos y el mismo bias en toda la imagen** (pesos compartidos).
Así un filtro que aprende a detectar un borde lo detecta en cualquier lugar de la casilla, con muy pocos parámetros.

| Capa | Qué hace | Parámetros |
|---|---|---|
| `RandomContrast`, `RandomBrightness` | Aumento de datos: cambia la luz al azar solo en entrenamiento | 0 |
| `Conv2D` 16 filtros 3×3 | Bordes y manchas simples. 16 × (9 pesos) | 144 |
| `BatchNormalization` | Normaliza la salida de cada filtro: entrena más rápido y estable | 2 por filtro entrenables |
| `ReLU` | Activación: max(0, z). No se satura como la sigmoide, así el gradiente llega a las primeras capas | 0 |
| `MaxPooling2D` 2×2 | Se queda con el máximo de cada bloque: reduce la imagen a la mitad y tolera corrimientos | 0 |
| `Conv2D` 32 y 64 filtros | Combinan lo anterior en formas más grandes (base, silueta) | 4.608 y 18.432 |
| `GlobalAveragePooling2D` | Promedia cada mapa: un número por filtro | 0 |
| `Dropout` 0,3 | Apaga neuronas al azar al entrenar, contra el sobreajuste | 0 |
| `Dense` 1, **sigmoide** | La neurona de salida: probabilidad de que la casilla esté ocupada | 65 |

Las convoluciones no llevan bias propio (`use_bias=False`) porque `BatchNormalization` ya suma uno después.
""")

py(r"""
def crear_cnn():
    capas = [keras.Input(Xtr.shape[1:]),
             keras.layers.RandomContrast(0.3), keras.layers.RandomBrightness(0.2, value_range=(0, 1))]
    for filtros in (16, 32, 64):
        capas += [keras.layers.Conv2D(filtros, 3, use_bias=False), keras.layers.BatchNormalization(momentum=0.9), keras.layers.ReLU()]
        capas += [keras.layers.MaxPooling2D()] if filtros < 64 else [keras.layers.GlobalAveragePooling2D()]
    capas += [keras.layers.Dropout(0.3), keras.layers.Dense(1, activation="sigmoid")]
    modelo = keras.Sequential(capas)
    modelo.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
    return modelo

cnn = crear_cnn()
cnn.summary()
""")

md(r"""
## 4. Entrenamiento

Optimizador **Adam** (descenso de gradiente con tasa de aprendizaje adaptativa por peso), pérdida **entropía cruzada**,
lotes de 64 casillas. Los gradientes llegan a cada filtro por **retropropagación**, igual que en el MLP del 2do parcial,
solo que con más capas. **Parada temprana:** si la pérdida de validación no mejora en 8 épocas, se detiene y se queda con
los mejores pesos.
""")

py(r"""
historia = cnn.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=40, batch_size=64, verbose=0,
                   callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
h = historia.history
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].plot(h["loss"], label="entrenamiento"); ax[0].plot(h["val_loss"], label="validación"); ax[0].set_title("pérdida")
ax[1].plot(h["accuracy"], label="entrenamiento"); ax[1].plot(h["val_accuracy"], label="validación"); ax[1].set_title("exactitud")
for a in ax: a.set_xlabel("época"); a.legend()
plt.tight_layout(); plt.show()
print(f"{len(h['loss'])} épocas; mejor pérdida de validación {min(h['val_loss']):.3f}")
""")

md(r"""
## 5. Resultados obtenidos
""")

py(r"""
p_te = cnn.predict(Xte, verbose=0).ravel()
pred = (p_te >= 0.5).astype(float)
vp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
fn = int(((pred == 0) & (yte == 1)).sum()); vn = int(((pred == 0) & (yte == 0)).sum())
exactitud = (vp + vn) / len(yte); precision = vp / (vp + fp); recall = vp / (vp + fn); f1 = 2 * precision * recall / (precision + recall)
auc = keras.metrics.AUC()(yte, p_te).numpy()

print("Matriz de confusión (filas = real, columnas = predicho)")
print(pd.DataFrame([[vn, fp], [fn, vp]], index=["vacía", "ocupada"], columns=["vacía", "ocupada"]))
print(f"\nexactitud {exactitud:.3f} · precisión {precision:.3f} · recall {recall:.3f} · F1 {f1:.3f} · AUC {auc:.3f}")
for t in partes:
    Xt, yt, _ = partes[t][2]
    print(f"  tablero {t}: exactitud {cnn.evaluate(Xt, yt, verbose=0)[1]:.3f}")

pd.DataFrame({"modelo": ["una neurona (2do parcial)", "red convolucional"],
              "entradas": ["4 números calculados a mano", "imagen de 60×60"],
              "parámetros": [neurona.count_params(), cnn.count_params()],
              "exactitud en prueba": [round(exactitud_neurona, 3), round(exactitud, 3)]})
""")

md(r"""
## 6. Qué aprendió la red

Los **16 filtros de la primera capa** son sus pesos 3×3. Abajo se ve qué resalta cada uno en una casilla ocupada: algunos
responden a bordes en una dirección, otros a zonas oscuras o claras. Nadie los programó: salieron del entrenamiento.
""")

py(r"""
conv1 = next(c for c in cnn.layers if isinstance(c, keras.layers.Conv2D))
pesos = conv1.get_weights()[0][..., 0, :]   # 3x3x16
fig, ax = plt.subplots(2, 16, figsize=(14, 2.4))
i = int(np.flatnonzero(yte == 1)[5])
mapas = keras.Model(cnn.inputs[0], cnn.layers[cnn.layers.index(conv1) + 2].output)(Xte[i:i + 1]).numpy()[0]   # tras BatchNorm y ReLU
for k in range(16):
    ax[0, k].imshow(pesos[..., k], cmap="bwr"); ax[1, k].imshow(mapas[..., k], cmap="magma")
    ax[0, k].axis("off"); ax[1, k].axis("off")
ax[0, 0].set_title("filtros 3×3", loc="left", fontsize=9); ax[1, 0].set_title("mapas de activación", loc="left", fontsize=9)
plt.tight_layout(); plt.show()
""")

md(r"""
### Dónde se equivoca
""")

py(r"""
errores = np.flatnonzero(pred != yte)
fig, ax = plt.subplots(2, 8, figsize=(12, 3.4))
for a, i in zip(ax.flat, errores[:16]):
    a.imshow(Xte[i, ..., 0], cmap="gray", vmin=0, vmax=1)
    a.set_title(f"real {'ocup.' if yte[i] else 'vacía'} · p={p_te[i]:.2f}", fontsize=8); a.axis("off")
for a in ax.flat[len(errores):]: a.axis("off")
plt.suptitle(f"{len(errores)} errores de {len(yte)} casillas de prueba"); plt.tight_layout(); plt.show()
""")

md(r"""
**Lectura de los errores.** Casi todos son casillas **vacías por las que pasa la silueta de una pieza vecina**: con la
cámara de costado, la pieza de al lado se tumba sobre la casilla y la red la confunde con una pieza propia. Es el mismo
caso difícil que tenía la neurona, pero ahora ocurre mucho menos.
""")

md(r"""
## 7. Secuencias: redes recurrentes, LSTM y GRU

Una partida es una **secuencia** de posiciones. Una red recurrente (RNN) lee una secuencia paso a paso y guarda un
**estado** que resume lo visto:

**hₜ = tanh(W·xₜ + U·hₜ₋₁ + b)**

Los mismos pesos W, U y el mismo bias b se usan en todos los pasos (pesos compartidos en el tiempo, igual que la
convolución los comparte en el espacio). Se entrena con **retropropagación a través del tiempo**: el gradiente vuelve
paso por paso y en cada uno se multiplica por U y por la derivada de tanh. Si esos factores son menores que 1, el
gradiente **se desvanece** y la RNN simple no aprende dependencias largas.

- **LSTM** agrega una **celda de memoria** cₜ y tres **puertas** (sigmoides entre 0 y 1): la de *olvido* decide qué
  borrar de la celda, la de *entrada* qué escribir y la de *salida* qué mostrar. La celda se actualiza **sumando**,
  cₜ = fₜ·cₜ₋₁ + iₜ·c̃ₜ, así el gradiente puede pasar muchos pasos sin desvanecerse.
- **GRU** simplifica la LSTM: dos puertas (*actualización* y *reinicio*) y sin celda aparte. Tiene menos parámetros y
  suele rendir parecido.

### Aplicación: ¿qué casillas cambiaron en esta jugada?

Para deducir la jugada, la app no necesita la ocupación absoluta sino **qué casillas cambiaron** respecto a la posición
anterior. Los errores de la CNN son **persistentes**: la silueta de una pieza vecina sigue en el mismo lugar mientras esa
pieza no se mueve. Al comparar una jugada con la anterior, ese error se cancela.

**Entrada de las redes recurrentes:** para cada casilla, la secuencia de lo que "ve" la CNN (los 64 valores de la capa
`GlobalAveragePooling2D`) en las últimas **4 posiciones**. **Salida:** probabilidad de que la casilla haya cambiado en la
última jugada. La CNN queda congelada: solo se entrenan las capas nuevas.

Comparo con:
- **CNN sola:** marcar como cambiada la casilla donde la decisión ocupada/vacía de la CNN difiere de la anterior.
- **Sin memoria:** una red densa que ve solo las 2 últimas posiciones.

Los cambios son pocos (unas 2 casillas de 64 por jugada), así que entreno con **pesos de clase** (un cambio vale 10
veces más) y elijo el umbral con validación. La métrica clave es **jugadas exactas**: el porcentaje de jugadas en que se
marcan exactamente las casillas que cambiaron, ni una más ni una menos.
""")

py(r"""
RECURRENTES = {"SimpleRNN": keras.layers.SimpleRNN, "LSTM": keras.layers.LSTM, "GRU": keras.layers.GRU}
gap = next(c for c in cnn.layers if isinstance(c, keras.layers.GlobalAveragePooling2D))
extractor = keras.Model(cnn.inputs[0], gap.output)   # lo que "ve" la CNN: 64 números por casilla
vistas = {t: (extractor.predict(X, verbose=0).reshape(-1, 64, 64), cnn.predict(X, verbose=0).reshape(-1, 64),
              y.reshape(-1, 64)) for t, (X, y, _) in partidas.items()}

def secuencias(k):
    # Por división (entrenamiento, validación, prueba): secuencias (jugadas, 64 casillas, k, 64), cambios reales y de la CNN
    partes_k = []
    for F, P, ocup in vistas.values():
        n = len(F)
        idx = np.clip(np.arange(n)[:, None] + np.arange(-k + 1, 1)[None], 0, None)   # posiciones i-k+1 .. i
        S = F[idx].transpose(0, 2, 1, 3)
        cambio = np.vstack([np.zeros((1, 64)), ocup[1:] != ocup[:-1]])
        cambio_cnn = np.vstack([np.zeros((1, 64)), (P[1:] >= .5) != (P[:-1] >= .5)])
        tr, va = int(.5 * n), int(.6 * n)   # misma división que antes; la posición 0 no tiene anterior
        partes_k.append([(S[c], cambio[c], cambio_cnn[c]) for c in (slice(1, tr), slice(tr, va), slice(va, n))])
    return [tuple(np.concatenate([p[j][i] for p in partes_k]) for i in range(3)) for j in range(3)]

def medir(pred, real):
    pred, real = pred.astype(bool), real.astype(bool)
    vp = (pred & real).sum()
    return {"precisión": round(vp / max(pred.sum(), 1), 3), "recall": round(vp / real.sum(), 3),
            "jugadas exactas": round((pred == real).all(1).mean(), 3)}

_, _, (_, real_te, cnn_te) = secuencias(1)
resultados = [{"modelo": "CNN sola (comparar decisiones)", "parámetros nuevos": 0, **medir(cnn_te, real_te)}]
probs = {}   # probabilidad de cambio de cada casilla en las jugadas de prueba, por modelo
for nombre, capa in {"sin memoria (2 posiciones)": None, **RECURRENTES}.items():
    keras.utils.set_random_seed(0)
    k = 2 if capa is None else 4
    (Str, Ytr, _), (Sva, Yva, _), (Ste, Yte, _) = secuencias(k)
    plano = lambda S: S.reshape(-1, k, S.shape[-1])
    oculta = [keras.layers.Flatten(), keras.layers.Dense(16, activation="tanh")] if capa is None else [capa(16)]
    m = keras.Sequential([keras.Input((k, Str.shape[-1]))] + oculta + [keras.layers.Dense(1, activation="sigmoid")])
    m.compile("adam", "binary_crossentropy")
    m.fit(plano(Str), Ytr.ravel(), validation_data=(plano(Sva), Yva.ravel()), epochs=60, batch_size=64, verbose=0,
          class_weight={0: 1, 1: 10}, callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])
    pv = m.predict(plano(Sva), verbose=0).reshape(Yva.shape)
    umbral = max(np.arange(.1, .96, .05), key=lambda u: ((pv >= u) == Yva).all(1).mean() + 1e-3 * ((pv >= u) == Yva).mean())
    p = m.predict(plano(Ste), verbose=0).reshape(Yte.shape)
    probs[nombre] = p
    resultados.append({"modelo": f"{nombre}" + ("" if capa is None else " (4 posiciones)"),
                       "parámetros nuevos": m.count_params(), **medir(p >= umbral, Yte)})

tabla = pd.DataFrame(resultados)
print(f"{len(real_te)} jugadas de prueba, {real_te.sum(1).mean():.1f} casillas cambiadas por jugada en promedio")
plt.figure(figsize=(7, 2.6)); plt.barh(tabla.modelo, tabla["jugadas exactas"], color="#4C78A8")
plt.xlabel("jugadas exactas (prueba)"); plt.xlim(0, 1); plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()
tabla
""")

md(r"""
### Elegir entre las jugadas legales

Hasta aquí cada casilla se decide por separado, y basta un error en una de las 64 para fallar la jugada. Pero en una
partida **solo pueden ocurrir jugadas legales**, y desde la posición anterior hay unas 30. Con la biblioteca
`python-chess` genero todas las jugadas legales y, para cada una, qué casillas cambiarían de ocupación. Elijo la jugada
**más probable** según las probabilidades de cambio de la red:

**puntaje(jugada) = Σ log p(casilla)** sobre las casillas que la jugada cambia **+ Σ log (1 − p(casilla))** sobre las que no.

Así un error en una casilla donde ninguna jugada legal produce un cambio no importa. Es lo que hace la app de mi
proyecto de grado al comparar candidatos. Para la CNN sola, la probabilidad de cambio sale de sus probabilidades de
ocupación en las dos posiciones: p·(1 − q) + (1 − p)·q.

Solo se evalúan las jugadas cuya posición anterior es conocida con certeza (se excluyen las que tuvieron correcciones
manuales; en la partida del tablero profesional son 8 jugadas). Esta columna se mide sobre las jugadas evaluables y
"jugadas exactas" sobre todas. Con solo la ocupación, dos capturas de la misma pieza a casillas distintas pueden verse iguales; en ese caso
cuenta como acierto, porque la ocupación no puede distinguirlas.
""")

py(r"""
try:
    import chess
except ImportError:   # en Colab no viene instalada
    import sys; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess"], check=True); import chess

def ocupacion_tablero(tablero):   # mismo orden que las casillas: fila 0 = rank 8, columna 0 = columna a
    return np.array([tablero.piece_at(chess.square(c, 7 - f)) is not None for f in range(8) for c in range(8)])

CARPETAS = {"profesional": "partidas/grande_1/dataset", "escolar": "partidas/escolar_1/dataset"}
candidatas, p_cnn = [], []   # por jugada de prueba: (cambios de cada jugada legal, cambio real), o None si no se evalúa
for t, carpeta in CARPETAS.items():
    pos, Pp, ocup = posiciones(carpeta), vistas[t][1], vistas[t][2] > 0
    for i in range(int(.6 * len(pos)), len(pos)):
        previa = chess.Board(pos[i - 1][1])
        cambios = []
        for jugada in previa.legal_moves:
            previa.push(jugada); cambios.append(ocupacion_tablero(previa) != ocup[i - 1]); previa.pop()
        cambios, real = np.array(cambios), ocup[i] != ocup[i - 1]
        evaluable = (cambios == real).all(1).any() and not pos[i][3] and not pos[i - 1][3]
        candidatas.append((cambios, real) if evaluable else None)
        p_cnn.append(Pp[i] * (1 - Pp[i - 1]) + (1 - Pp[i]) * Pp[i - 1])
assert len(candidatas) == len(real_te)

def jugada_legal(p):   # proporción de jugadas evaluables en que la jugada legal más probable es la correcta
    aciertos = []
    for (cambios, real), pj in ((c, pj) for c, pj in zip(candidatas, p) if c is not None):
        lp = np.log(np.clip(pj, 1e-6, 1 - 1e-6)); lq = np.log(np.clip(1 - pj, 1e-6, 1 - 1e-6))
        mejor = cambios[np.argmax((cambios * lp + ~cambios * lq).sum(1))]
        aciertos.append((mejor == real).all())
    return round(np.mean(aciertos), 3)

evaluables = sum(c is not None for c in candidatas)
print(f"{evaluables} de {len(candidatas)} jugadas de prueba evaluables; "
      f"{np.mean([len(c[0]) for c in candidatas if c is not None]):.0f} jugadas legales en promedio por posición")
tabla["jugada legal más probable"] = [jugada_legal(p_cnn)] + [jugada_legal(probs[n]) for n in probs]
plt.figure(figsize=(7, 2.8)); yy = np.arange(len(tabla))
plt.barh(yy - .2, tabla["jugadas exactas"], .4, label="casilla por casilla", color="#9EB9D4")
plt.barh(yy + .2, tabla["jugada legal más probable"], .4, label="jugada legal más probable", color="#4C78A8")
plt.yticks(yy, tabla.modelo); plt.xlim(0, 1); plt.xlabel("jugadas correctas (prueba)"); plt.legend(loc="lower right")
plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()
tabla
""")

md(r"""
## 8. Seis partidas y una señal nueva

Después se registraron **4 partidas más** (2 en cada tablero), con la app guardando además una foto a color con 2
casillas de margen. Con ellas se prueba lo que pasa con la red entrenada solo con las 2 primeras partidas, y si
**reentrenar con las 6** la mejora. La división es la misma: en cada partida, el primer 50 % entrenamiento, el 10 %
siguiente validación y el último 40 % prueba. La red y el entrenamiento son los mismos de la sección 3.
""")

py(r"""
NUEVAS = {"grande_2": "profesional", "grande_3": "profesional", "escolar_2": "escolar", "escolar_3": "escolar"}
TABLERO = {"profesional": "profesional", "escolar": "escolar", **NUEVAS}   # tablero de cada partida
nuevas = {n: recortes(f"partidas/{n}/dataset") for n in NUEVAS}
partes6 = {**partes, **{n: dividir(*d) for n, d in nuevas.items()}}
def juntar6(k, nombres):   # k = 0 entrenamiento, 1 validación, 2 prueba
    return np.concatenate([partes6[n][k][0] for n in nombres]), np.concatenate([partes6[n][k][1] for n in nombres])
for n, (X, y, imagen) in nuevas.items():
    print(f"{n}: {len(set(imagen))} posiciones")

keras.utils.set_random_seed(0)
cnn6 = crear_cnn()
cnn6.fit(*juntar6(0, partes6), validation_data=juntar6(1, partes6), epochs=40, batch_size=64, verbose=0,
         callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])

filas = []
for nombre, m in (("entrenada con 2 partidas", cnn), ("entrenada con 6 partidas", cnn6)):
    fila = {"red": nombre}
    for grupo, ns in (("partidas viejas", list(partes)), ("partidas nuevas", list(NUEVAS))):
        for t in ("profesional", "escolar"):
            X, y = juntar6(2, [n for n in ns if TABLERO[n] == t])
            fila[f"{grupo}, {t}"] = round(np.mean((m.predict(X, verbose=0).ravel() >= .5) == y), 3)
    filas.append(fila)
pd.DataFrame(filas).set_index("red")   # exactitud por casilla en las posiciones de prueba
""")

md(r"""
### El cambio de apariencia

Varios errores al elegir la jugada eran **piezas que en realidad nunca salieron de su casilla**: la red de ocupación
dudaba y la jugada que la movía quedaba con buen puntaje. Una casilla de origen que **se ve igual** en la foto anterior y
en la siguiente casi seguro no cambió. Por eso se agrega una segunda señal: para cada casilla, cuánto cambió la parte
donde apoya la pieza entre las dos fotos a color (el logaritmo del error cuadrático medio). Una **regresión logística de
una variable** (una neurona con sigmoide), entrenada con las jugadas de entrenamiento, convierte ese número en
probabilidad de cambio. Esta señal también detecta las capturas, que cambian la apariencia sin cambiar la ocupación.

El puntaje de cada jugada legal suma las dos señales:

**puntaje = Σ log p_ocupación + Σ log (1 − p_ocupación) + Σ log p_apariencia + Σ log (1 − p_apariencia)**

Se evalúa en el último 40 % de las 4 partidas nuevas, con las probabilidades de la red de 6 partidas.
""")

py(r"""
import collections
PX = 40   # la foto a color se reduce a 480×480 con 2 casillas de margen: 12 casillas de 40 píxeles

def base(g, f, c):   # mitad de la casilla del lado de la cámara: donde apoya la pieza
    return g[(2 + f) * PX + 4:(3 + f) * PX - 4, (2 + c) * PX + 20:(3 + c) * PX - 2]
def contenido(b):    # qué hay en cada casilla, mismo orden que antes
    return np.array([str(b.piece_at(chess.square(c, 7 - f))) for f in range(8) for c in range(8)])
def cambio_apariencia(g0, g1):
    return np.array([np.log(np.mean((base(g1, f, c) - base(g0, f, c)) ** 2) + 1e-6) for f in range(8) for c in range(8)])
def foto_color(ruta):
    g = np.asarray(Image.open(str(ruta).replace(".png", "_color.jpg")).resize((480, 480), Image.BILINEAR), dtype=np.float32)
    return (g - g.mean((0, 1))) / g.std((0, 1))   # normalizada por foto, contra cambios de luz
def corregidas(carpeta):   # imágenes con más de una línea en el registro: posiciones corregidas desde la web
    lineas = [l for txt in Path(carpeta).glob("p*.txt") for l in txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {k for k, v in collections.Counter(l.split("\t")[0] for l in lineas).items() if v > 1}

datos6 = {n: (posiciones(f"partidas/{n}/dataset"), cnn6.predict(nuevas[n][0], verbose=0).reshape(-1, 64)) for n in NUEVAS}
fotos = {n: [foto_color(r) for r, *_ in pos] for n, (pos, _) in datos6.items()}

# Regresión logística de una variable, con las jugadas de entrenamiento (primer 50 %)
xs, ys = [], []
for n, (pos, _) in datos6.items():
    for i in range(1, int(.5 * len(pos))):
        if not pos[i][3] and not pos[i - 1][3]:
            xs.append(cambio_apariencia(fotos[n][i - 1], fotos[n][i]))
            ys.append(contenido(chess.Board(pos[i][1])) != contenido(chess.Board(pos[i - 1][1])))
xs, ys = np.concatenate(xs), np.concatenate(ys).astype(float)
z = (xs - xs.mean()) / xs.std(); w, b = 0.0, 0.0
for _ in range(20000):
    p = 1 / (1 + np.exp(-(w * z + b)))
    w -= 0.5 * np.mean((p - ys) * z); b -= 0.5 * np.mean(p - ys)
w, b = w / xs.std(), b - w * xs.mean() / xs.std()   # de vuelta a la escala original
print(f"apariencia: peso {w:.2f}, bias {b:.2f} ({len(ys)} casillas de entrenamiento)")

log_p = lambda cambia, p: (cambia * np.log(np.clip(p, 1e-6, 1)) + ~cambia * np.log(np.clip(1 - p, 1e-6, 1))).sum()
aciertos = {"ocupación": [], "ocupación + apariencia": []}; limpia = []
for n, (pos, P) in datos6.items():
    malas = corregidas(f"partidas/{n}/dataset")
    for i in range(int(.6 * len(pos)), len(pos)):
        if pos[i][3] or pos[i - 1][3]:
            continue
        previa, real = chess.Board(pos[i - 1][1]), chess.Board(pos[i][1]).board_fen()
        pc = P[i] * (1 - P[i - 1]) + (1 - P[i]) * P[i - 1]
        pa = 1 / (1 + np.exp(-(w * cambio_apariencia(fotos[n][i - 1], fotos[n][i]) + b)))
        antes = contenido(previa); puntos = []
        for j in previa.legal_moves:
            previa.push(j); despues = contenido(previa); ok = previa.board_fen() == real; previa.pop()
            so = log_p((despues != "None") != (antes != "None"), pc)
            puntos.append((so, so + log_p(despues != antes, pa), ok))
        if not any(ok for *_, ok in puntos):
            continue   # el cambio registrado no es una jugada legal: no se evalúa
        aciertos["ocupación"].append(max(puntos, key=lambda t: t[0])[2])
        aciertos["ocupación + apariencia"].append(max(puntos, key=lambda t: t[1])[2])
        limpia.append(pos[i][0].name not in malas and pos[i - 1][0].name not in malas)

limpia = np.array(limpia)
pd.DataFrame([{"señales": k, "jugadas": len(v), "jugada correcta": round(np.mean(v), 3),
               "sin posiciones corregidas en la web": f"{np.array(v)[limpia].sum()} de {limpia.sum()}"}
              for k, v in aciertos.items()])
""")

md(r"""
**Lectura.** Reentrenar con las 6 partidas es lo que más mejora: en las partidas nuevas, la red de 2 partidas falla
mucho más que en las viejas, porque nunca vio esas fotos (otra luz, otra posición del celular). El cambio de apariencia
corrige varios de los errores de piezas que no se movieron.

Los errores que quedan caen en **posiciones corregidas desde la web**: al corregir una jugada mal registrada, la web
guarda el FEN correcto, pero la foto de esa posición es de otro momento y casi igual a la anterior. Sin esas posiciones
se aciertan todas las jugadas, así que esos errores son de los datos, no de la red. Entrenar la red **sin** esas
posiciones (`experimentos/proto_ocup7.py`) da peor exactitud: son cerca del 20 % de los datos y en cada una solo 2 a 4 de
las 64 casillas están mal, así que conviene más tenerlas que descartarlas.
""")

md(r"""
## 9. Conclusiones

- **La CNN supera a la neurona con los mismos datos y la misma división:** 0,959 de exactitud frente a 0,847, con F1 0,947
  y AUC 0,985. Los errores bajan de 1 de cada 7 casillas a 1 de cada 24.
- **Ya no hay que diseñar las entradas.** En el 2do parcial calculé a mano brillo, contraste y bordes, y los normalicé
  por foto. La CNN aprende sus propios filtros a partir de la imagen. El costo: 23.697 parámetros en lugar de 5, y
  minutos de entrenamiento en lugar de segundos.
- **El contexto importa.** La ventana incluye media casilla alrededor para que la red distinga la base de una pieza de la
  silueta de la vecina. Aun así, ese sigue siendo el error principal.
- **Entrenar una CNN es menos estable.** Con `BatchNormalization` y pocos lotes por época, la pérdida de validación salta
  de una época a otra. Usé un *momentum* de 0,9 para que los promedios de BatchNorm se adapten rápido, y parada
  temprana para quedarme con los mejores pesos.
- **Mirar la secuencia sirve, pero por comparar, no por recordar mucho.** Comparando solo las decisiones de la CNN, se
  detectan exactas pocas jugadas, y la cifra es inestable: entre el 10 % y el 28 % según el entrenamiento. La CNN no
  sale idéntica en cada corrida (en la CPU el orden de las operaciones varía) y basta que una sola de las 64 casillas
  cambie de decisión para arruinar la jugada. Las redes que aprenden a comparar la posición actual con las anteriores
  llegan a cerca del 50 % en todas las corridas. Pero la red **sin memoria** que ve solo 2 posiciones rinde lo mismo que SimpleRNN, LSTM y GRU
  con 4. Este problema no tiene dependencias largas: lo que cambió se ve entre una jugada y la siguiente. Las puertas de
  LSTM y GRU sirven cuando la información está muchos pasos atrás, y aquí no lo está.
- **La regla del juego vale más que la memoria.** Si en lugar de decidir casilla por casilla elijo la **jugada legal más
  probable**, más del 80 % de las jugadas sale correcta con cualquiera de los modelos, incluida la CNN sola. Un error en
  una casilla donde ninguna jugada legal produce un cambio deja de importar. Es la misma idea que usa la app de mi
  proyecto de grado, y es probablemente lo que hace tan precisas a las apps comerciales.
- **Más partidas y el cambio de apariencia.** La red entrenada con 2 partidas baja mucho en fotos nuevas; reentrenada con
  6 vuelve a acertar cerca del 97 % de las casillas. Sumar cuánto cambió la apariencia de cada casilla corrige parte de
  los errores de piezas que no se movieron, y la jugada correcta pasa de cerca del 86 % a cerca del 91 %. Lo que queda
  viene de fotos guardadas en otro momento al corregir desde la web.
- **Límites.** Las pruebas tienen entre 40 y 68 jugadas, así que una diferencia de 2 o 3 jugadas no es significativa.
  Las cifras cambian un poco entre corridas, porque la CNN no sale idéntica en cada entrenamiento.

**Siguiente paso:** que la web guarde la foto correcta al corregir una posición, que pregunte cuando dos jugadas tienen
puntajes parecidos, y probar una red siamesa que compare directamente la casilla antes y después.
""")


def notebook():
    celdas = []
    for tipo, texto in CELDAS:
        c = {"cell_type": tipo, "metadata": {}, "source": texto.splitlines(keepends=True)}
        if tipo == "code":
            c.update(outputs=[], execution_count=None)
        celdas.append(c)
    return {"cells": celdas, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                         "accelerator": "GPU"}}


salida = Path(__file__).parent / "cnn_casilla_ocupada.ipynb"
salida.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{salida.name}: {len(CELDAS)} celdas")
