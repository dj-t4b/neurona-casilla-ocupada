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
justa.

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

## 7. Conclusiones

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
- **Límites.** Son solo 2 partidas y 99 posiciones, y el tablero profesional (0,930) queda por debajo del escolar (0,980).

**Siguiente paso:** reconocer **qué pieza** hay en cada casilla con *transfer learning*, usando una ventana que incluya
la silueta completa, y usar una **LSTM/GRU** sobre la secuencia de jugadas para corregir errores aislados.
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
