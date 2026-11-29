# Arma neurona_casilla_ocupada.ipynb (para Colab) a partir de las celdas de abajo.
# Uso: python armar_notebook.py          -> escribe el notebook
#      python armar_notebook.py --probar -> ademas ejecuta todas las celdas de codigo en orden (sin Keras si no esta)
import json
import sys
from pathlib import Path

CELDAS = []


def md(texto):
    CELDAS.append(("markdown", texto.strip("\n")))


def py(codigo):
    CELDAS.append(("code", codigo.strip("\n")))


md(r"""
# Una neurona que ve si una casilla de ajedrez está ocupada

**Proyecto del 2do parcial, Redes Neuronales (SIS-415).**

**Problema planteado.** Para digitalizar una partida de ajedrez desde la cámara de un celular, primero hay que saber qué
casillas tienen pieza. Este notebook entrena **una neurona artificial** que, mirando una sola casilla de una foto del
tablero, decide si está **ocupada (1) o vacía (0)**.

**De dónde salen los datos.**
- **15 fotos** de 2 tableros reales (uno profesional blanco y negro y uno escolar rojo y crema), en posición inicial y con
  iluminación variada: luz natural, poca luz, reflejos y lámpara con sombras.
- **Dos partidas completas, una en cada tablero**, registradas con la app de mi proyecto de grado. Por cada jugada, la
  app guarda el tablero enderezado y la posición en notación FEN. De ahí sale la etiqueta de cada casilla sin anotar nada
  a mano. Las partidas ponen piezas en todo el tablero, no solo en las filas 1, 2, 7 y 8.

Cada foto se endereza y se corta en 64 casillas. Cada casilla es una fila del archivo `datos_casillas.csv`.
""")

py(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# En Colab: descarga los datos (CSV e imágenes de las partidas) del repositorio del proyecto.
if not Path("datos_casillas.csv").exists():
    import os, subprocess
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/dj-t4b/neurona-casilla-ocupada.git"], check=True)
    os.chdir("neurona-casilla-ocupada")
datos = pd.read_csv("datos_casillas.csv")
np.random.seed(0)
print(datos.shape)
datos.groupby(["origen", "tablero"]).agg(imagenes=("imagen", "nunique"), casillas=("ocupada", "size"),
                                         ocupadas=("ocupada", "sum"))
""")

md(r"""
## 1. Entradas definidas

Para cada casilla se mide la **zona donde apoya la base de la pieza**. Ese es el centro de la casilla, corrido hacia la
cámara. Las piezas altas se recuestan sobre la casilla de atrás, así que mirar la base es más confiable.

| Entrada | Qué mide | Por qué sirve |
|---|---|---|
| `brillo` | gris medio de la zona (0 negro, 1 blanco) | una pieza cambia el brillo de la casilla |
| `contraste` | desviación estándar del gris | una casilla vacía es lisa; una pieza tiene sombras y reflejos |
| `bordes` | magnitud media del gradiente | el contorno de la pieza deja bordes; la casilla vacía casi no tiene |
| `clara` | 1 si la casilla es clara, 0 si es oscura | el mismo brillo significa cosas distintas en cada color |
| `*_rel` | las tres primeras **menos la mediana de las casillas del mismo color en esa foto** | quita el efecto de la iluminación de cada foto |

La **salida** es `ocupada`: 1 si hay pieza y 0 si está vacía. La columna `pieza` (vacía, blanca o negra) solo se usa para analizar errores.
""")

py(r"""
ENTRADAS_POBRES = ["brillo", "clara"]
ENTRADAS = ["brillo_rel", "contraste_rel", "bordes_rel", "clara"]

# Brillo medio por grupo: por qué el brillo solo no alcanza
datos.groupby(["clara", "pieza"]).brillo.mean().unstack().round(2)
""")

md(r"""
Con el **brillo solo** aparece un problema. Una pieza **negra** oscurece una casilla clara, pero una pieza **blanca** aclara una
casilla oscura. "Ocupada" puede ser más clara o más oscura según el color de la casilla y de la pieza. Es el mismo tipo de
problema que el **XOR**, y lo vamos a ver en la sección 4.

## 2. La neurona: pesos, bias y función de activación

Una neurona calcula una **suma ponderada** de sus entradas más un **bias** y le aplica una **función de activación**:

$$z = \sum_i w_i\,x_i + b \qquad \hat y = f(z)$$

Primero, **una neurona armada a mano**, con activación **escalón** (como el perceptrón): elijo los pesos mirando los datos.
Si la casilla tiene más contraste y más bordes que las demás de su color, hay una pieza.
""")

py(r"""
escalon = lambda z: (z >= 0).astype(float)
# pesos de brillo_rel, contraste_rel, bordes_rel, clara: más oscura, con más contraste y más bordes que
# las casillas de su color => pieza (contraste y bordes varían poco, por eso sus pesos son más grandes)
w_mano = np.array([-4.0, 20.0, 80.0, 0.0])
b_mano = -0.4                                # bias: cuánta evidencia hace falta para decir "ocupada"

X_todo = datos[ENTRADAS].values
z = X_todo @ w_mano + b_mano
pred_mano = escalon(z)
print("Exactitud de la neurona armada a mano:", np.mean(pred_mano == datos.ocupada.values).round(3))
datos.assign(z=z.round(2), prediccion=pred_mano)[ENTRADAS + ["z", "prediccion", "ocupada", "pieza"]].sample(6, random_state=1)
""")

md(r"""
Funciona bastante, pero los pesos los adiviné yo. Para que la neurona **aprenda** los pesos, cambio el escalón por una
función **derivable**: con la derivada se sabe hacia dónde mover cada peso.
""")

py(r"""
zs = np.linspace(-5, 5, 200)
sigmoide = lambda z: 1 / (1 + np.exp(-z))
fig, ax = plt.subplots(1, 4, figsize=(14, 2.8))
for a, (nombre, f) in zip(ax, [("escalón", lambda z: (z >= 0) * 1.0), ("sigmoide", sigmoide),
                               ("tanh", np.tanh), ("ReLU", lambda z: np.maximum(0, z))]):
    a.plot(zs, f(zs)); a.set_title(nombre); a.axhline(0, color="gray", lw=.5); a.axvline(0, color="gray", lw=.5)
plt.tight_layout(); plt.show()
""")

md(r"""
**Función de activación elegida: sigmoide.** Su salida está entre 0 y 1, así que se lee como la **probabilidad de que la
casilla esté ocupada**. Con un umbral de 0,5 se decide la clase. Además es derivable:
$\sigma'(z) = \sigma(z)\,(1-\sigma(z))$.

## 3. Entrenamiento: pérdida, descenso de gradiente y retropropagación

**Pérdida.** Como la salida es una probabilidad, uso la **entropía cruzada binaria**:
$L = -\frac1n\sum [\,y\log\hat y + (1-y)\log(1-\hat y)\,]$.
El error cuadrático medio (MSE) también sirve, pero con sigmoide aprende más lento cuando la neurona se equivoca mucho.

**Gradiente por la regla de la cadena** (retropropagación con una sola neurona):

$$\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial \hat y}\cdot\frac{\partial \hat y}{\partial z}\cdot\frac{\partial z}{\partial w_i}
= (\hat y - y)\,x_i \qquad \frac{\partial L}{\partial b} = \hat y - y$$

**Descenso de gradiente:** $w \leftarrow w - \eta\,\frac{\partial L}{\partial w}$, donde $\eta$ es la tasa de aprendizaje.
Una **época** es una pasada por todos los datos. Con `lote=None` se usa todo el conjunto en cada paso (*batch*); con
`lote=32`, mini-lotes (*mini-batch*); con `lote=1`, un ejemplo por paso (*estocástico, SGD*).
""")

py(r"""
class Neurona:
    # Una neurona sigmoide entrenada con descenso de gradiente (numpy puro).
    def __init__(self, lr=0.5, epocas=300, lote=None, l2=0.0, semilla=0):
        self.lr, self.epocas, self.lote, self.l2 = lr, epocas, lote, l2
        self.rng = np.random.default_rng(semilla)

    def _normalizar(self, X):
        return (X - self.media) / self.desv

    def probabilidad(self, X):
        return sigmoide(self._normalizar(X) @ self.w + self.b)

    def predecir(self, X, umbral=0.5):
        return (self.probabilidad(X) >= umbral).astype(float)

    @staticmethod
    def perdida(p, y):
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def entrenar(self, X, y, X_val=None, y_val=None):
        # Las entradas se estandarizan con la media y desviación del entrenamiento
        self.media, self.desv = X.mean(0), X.std(0) + 1e-9
        Xn = self._normalizar(X)
        self.w, self.b = self.rng.normal(0, 0.01, X.shape[1]), 0.0
        self.historia = {"entrenamiento": [], "validacion": []}
        n = len(y)
        lote = self.lote or n
        for _ in range(self.epocas):
            orden = self.rng.permutation(n)
            for i in range(0, n, lote):
                idx = orden[i:i + lote]
                p = sigmoide(Xn[idx] @ self.w + self.b)          # hacia adelante
                error = p - y[idx]                               # dL/dz
                grad_w = Xn[idx].T @ error / len(idx) + self.l2 * self.w   # regla de la cadena (+ L2)
                grad_b = error.mean()
                self.w -= self.lr * grad_w                       # descenso de gradiente
                self.b -= self.lr * grad_b
            self.historia["entrenamiento"].append(self.perdida(self.probabilidad(X), y))
            if X_val is not None:
                self.historia["validacion"].append(self.perdida(self.probabilidad(X_val), y_val))
        return self
""")

md(r"""
**División de los datos.** Uso las posiciones de las dos partidas, que tienen piezas en cualquier casilla. Divido cada
partida **en el orden en que se jugó**: el primer 50 % de las posiciones para entrenamiento, el siguiente 10 % para
validación y el último 40 % para prueba. Así la prueba incluye los dos tableros y posiciones de final que la neurona
nunca vio. Si las mezclara al azar, dos posiciones casi idénticas, una jugada antes y una después, caerían una en
entrenamiento y otra en prueba, y el resultado saldría inflado.
""")

py(r"""
partida = datos[datos.origen == "partida"]
tr_img, va_img, te_img = [], [], []
for tablero, imgs in partida.groupby("tablero", sort=False).imagen.unique().items():   # una partida por tablero
    n_img = len(imgs)
    tr_img += list(imgs[:int(.5 * n_img)]); va_img += list(imgs[int(.5 * n_img):int(.6 * n_img)]); te_img += list(imgs[int(.6 * n_img):])
entrenamiento, validacion, prueba = (partida[partida.imagen.isin(s)] for s in (tr_img, va_img, te_img))
print(f"imágenes: {len(tr_img)} entrenamiento, {len(va_img)} validación, {len(te_img)} prueba (de las 2 partidas)")

def xy(df, cols=ENTRADAS):
    return df[cols].values, df.ocupada.values.astype(float)

Xtr, ytr = xy(entrenamiento); Xva, yva = xy(validacion); Xte, yte = xy(prueba)
neurona = Neurona(lr=0.5, epocas=300).entrenar(Xtr, ytr, Xva, yva)
print("Exactitud en prueba:", np.mean(neurona.predecir(Xte) == yte).round(3))

plt.figure(figsize=(6, 3))
plt.plot(neurona.historia["entrenamiento"], label="entrenamiento")
plt.plot(neurona.historia["validacion"], label="validación")
plt.xlabel("época"); plt.ylabel("pérdida (entropía cruzada)"); plt.legend(); plt.title("Curva de aprendizaje"); plt.show()
""")

md(r"""
### Pesos y bias aprendidos

Las entradas están estandarizadas (media 0, desviación 1), así que el tamaño de cada peso compara qué tanto pesa cada
entrada en la decisión.
""")

py(r"""
pd.DataFrame({"entrada": ENTRADAS + ["bias"], "peso": np.r_[neurona.w, neurona.b].round(3)})
""")

md(r"""
## 4. El problema XOR: cuándo una sola neurona no alcanza

Con solo `brillo` y `clara`, las casillas ocupadas quedan en dos esquinas opuestas del plano: piezas negras en casillas
claras (abajo a la derecha) y piezas blancas en casillas oscuras (arriba a la izquierda). Una neurona dibuja **una sola
recta**, así que no las puede separar. Pruebo **entrenando con el tablero profesional y probando con el escolar**, que la
neurona nunca vio.
""")

py(r"""
fotos = datos[datos.origen == "foto inicial"]
prof, esc = fotos[fotos.tablero == "profesional"], fotos[fotos.tablero == "escolar"]

fig, ax = plt.subplots(figsize=(6, 3.5))
jitter = np.random.default_rng(0).normal(0, .04, len(prof))
for pieza, color in [("vacia", "tab:gray"), ("blanca", "gold"), ("negra", "black")]:
    s = prof.pieza.values == pieza
    ax.scatter(prof.clara.values[s] + jitter[s], prof.brillo.values[s], s=8, c=color, label=pieza, alpha=.6)
ax.set_xticks([0, 1]); ax.set_xticklabels(["casilla oscura", "casilla clara"]); ax.set_ylabel("brillo"); ax.legend()
ax.set_title("Ocupadas = negras sobre clara o blancas sobre oscura (XOR)"); plt.show()

Xp, yp = xy(prof, ENTRADAS_POBRES); Xe, ye = xy(esc, ENTRADAS_POBRES)
una = Neurona(lr=0.5, epocas=500).entrenar(Xp, yp)
print("Una neurona, brillo + color -> exactitud en el tablero escolar:", np.mean(una.predecir(Xe) == ye).round(3))
""")

md(r"""
### Solución 1: una capa oculta (perceptrón multicapa)

Con una **capa oculta**, cada neurona oculta traza su propia recta y la de salida las combina. Así se pueden separar las dos
esquinas. El entrenamiento es **retropropagación**: el error de la salida se reparte hacia la capa oculta con la regla de la
cadena.

$$\delta_{\text{salida}} = \hat y - y \qquad \delta_{\text{oculta}} = (\delta_{\text{salida}}\,W_2)\odot(1 - h^2)$$
""")

py(r"""
class MLP:
    # Perceptrón multicapa: entradas -> capa oculta tanh -> 1 neurona sigmoide. Retropropagación en numpy.
    def __init__(self, ocultas=6, lr=0.5, epocas=3000, l2=0.0, inicio="xavier", semilla=0):
        self.ocultas, self.lr, self.epocas, self.l2, self.inicio = ocultas, lr, epocas, l2, inicio
        self.rng = np.random.default_rng(semilla)

    def _adelante(self, Xn):
        h = np.tanh(Xn @ self.W1 + self.b1)
        return h, sigmoide(h @ self.W2 + self.b2)

    def probabilidad(self, X):
        return self._adelante((X - self.media) / self.desv)[1]

    def predecir(self, X):
        return (self.probabilidad(X) >= .5).astype(float)

    def entrenar(self, X, y):
        self.media, self.desv = X.mean(0), X.std(0) + 1e-9
        Xn = (X - self.media) / self.desv
        n_in = X.shape[1]
        escala = 0.0 if self.inicio == "ceros" else np.sqrt(1 / n_in)   # Xavier: varianza 1/entradas
        self.W1 = self.rng.normal(0, 1, (n_in, self.ocultas)) * escala
        self.b1 = np.zeros(self.ocultas)
        self.W2 = self.rng.normal(0, 1, self.ocultas) * (0.0 if self.inicio == "ceros" else np.sqrt(1 / self.ocultas))
        self.b2 = 0.0
        self.historia = []
        for _ in range(self.epocas):
            h, p = self._adelante(Xn)
            d2 = p - y                                          # error en la salida
            d1 = np.outer(d2, self.W2) * (1 - h ** 2)           # error retropropagado a la capa oculta
            self.W2 -= self.lr * (h.T @ d2 / len(y) + self.l2 * self.W2)
            self.b2 -= self.lr * d2.mean()
            self.W1 -= self.lr * (Xn.T @ d1 / len(y) + self.l2 * self.W1)
            self.b1 -= self.lr * d1.mean(0)
            self.historia.append(Neurona.perdida(p, y))
        return self

mlp = MLP(ocultas=6).entrenar(Xp, yp)
print("MLP (6 ocultas), brillo + color -> exactitud en el tablero escolar:", np.mean(mlp.predecir(Xe) == ye).round(3))
""")

md(r"""
### Solución 2: mejores entradas

En lugar de agregar capas, se puede dar a la neurona entradas que ya separen los casos: contraste y bordes, y las tres
**relativas a su foto**. Con eso alcanza una sola neurona, y es la solución que usa este proyecto.
""")

py(r"""
Xp4, yp4 = xy(prof); Xe4, ye4 = xy(esc)
tabla = []
for nombre, cols in [("brillo + color", ENTRADAS_POBRES), ("brillo, contraste, bordes + color", ["brillo", "contraste", "bordes", "clara"]),
                     ("las mismas relativas a su foto", ENTRADAS)]:
    a, b_ = xy(prof, cols); c, d = xy(esc, cols)
    tabla.append({"entradas": nombre,
                  "una neurona": np.mean(Neurona(epocas=500).entrenar(a, b_).predecir(c) == d).round(3),
                  "MLP 6 ocultas": np.mean(MLP().entrenar(a, b_).predecir(c) == d).round(3)})
pd.DataFrame(tabla)
""")

md(r"""
## 5. Resultados: métricas de clasificación

**Umbral de decisión.** La neurona da una probabilidad, y por defecto se dice "ocupada" desde 0,5. Pero ese umbral se
puede elegir. Lo elijo con el conjunto de **validación**, no con el de prueba, para no hacer trampa.

Hace falta porque las entradas relativas comparan cada casilla con la mediana de su color en la foto. En la apertura, con
muchas piezas, esa mediana incluye casillas ocupadas; en el final, casi todas están vacías. Las probabilidades se corren un
poco entre el principio y el final de la partida, y el umbral lo compensa.
""")

py(r"""
umbrales = np.round(np.arange(0.3, 0.91, 0.05), 2)
p_val = neurona.probabilidad(Xva)
acierto_val = [np.mean((p_val >= u) == yva) for u in umbrales]
umbral = umbrales[int(np.argmax(acierto_val))]
plt.figure(figsize=(5, 2.8)); plt.plot(umbrales, acierto_val, marker="o"); plt.axvline(umbral, color="red", ls="--")
plt.xlabel("umbral"); plt.ylabel("exactitud en validación"); plt.title(f"Umbral elegido: {umbral}"); plt.show()
print(f"Exactitud en prueba con umbral 0,5: {np.mean(neurona.predecir(Xte) == yte):.3f}  |  con umbral {umbral}: "
      f"{np.mean(neurona.predecir(Xte, umbral) == yte):.3f}")
""")

md(r"""
Sobre las posiciones de **prueba** de las dos partidas, que la neurona no vio al entrenar, con el umbral elegido:
""")

py(r"""
def matriz_confusion(y, pred):
    vp = np.sum((pred == 1) & (y == 1)); vn = np.sum((pred == 0) & (y == 0))
    fp = np.sum((pred == 1) & (y == 0)); fn = np.sum((pred == 0) & (y == 1))
    return vp, vn, fp, fn

def metricas(y, pred):
    vp, vn, fp, fn = matriz_confusion(y, pred)
    precision = vp / (vp + fp); recall = vp / (vp + fn)
    return {"exactitud": (vp + vn) / len(y), "precisión": precision, "recall (sensibilidad)": recall,
            "F1": 2 * precision * recall / (precision + recall)}

def curva_roc(y, puntaje):
    orden = np.argsort(-puntaje)
    y = y[orden]
    tpr = np.r_[0, np.cumsum(y) / y.sum()]
    fpr = np.r_[0, np.cumsum(1 - y) / (1 - y).sum()]
    return fpr, tpr, np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)

pred = neurona.predecir(Xte, umbral)
vp, vn, fp, fn = matriz_confusion(yte, pred)
print(pd.DataFrame([[vn, fp], [fn, vp]], index=["real: vacía", "real: ocupada"], columns=["pred: vacía", "pred: ocupada"]))
print()
print(pd.Series(metricas(yte, pred)).round(3).to_string())
print()
print("Exactitud por tipo de casilla:")
print(prueba.assign(acierto=pred == yte).groupby("pieza").acierto.mean().round(3).to_string())

fpr, tpr, auc = curva_roc(yte, neurona.probabilidad(Xte))
plt.figure(figsize=(4, 4)); plt.plot(fpr, tpr, label=f"neurona (AUC = {auc:.3f})"); plt.plot([0, 1], [0, 1], "--", color="gray", label="azar")
plt.xlabel("falsos positivos (FPR)"); plt.ylabel("verdaderos positivos (TPR)"); plt.title("Curva ROC"); plt.legend(); plt.show()
""")

md(r"""
**Cómo leerlo.**
- **Precisión:** de las casillas que la neurona marcó como ocupadas, cuántas lo estaban.
- **Recall:** de las ocupadas de verdad, cuántas encontró.
- **F1:** combina las dos.
- **AUC:** la probabilidad de que una casilla ocupada reciba un puntaje mayor que una vacía. Vale 0,5 si la neurona
  adivina al azar y 1 si nunca se equivoca.

**Dónde falla:** casi nunca se le escapa una pieza (recall alto). Su error típico es **marcar como ocupada una casilla
vacía**: la pieza de la casilla vecina se recuesta sobre ella en la imagen, o le cae una sombra. Le siguen las **piezas
blancas sobre casillas claras**, el caso XOR que queda. Para digitalizar partidas este balance conviene: la app compara
contra las jugadas legales, así que una casilla vacía mal marcada se descarta más fácil que una pieza que no se vio.

## 6. Hiperparámetros: tasa de aprendizaje y tamaño de lote
""")

py(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for lr in [0.01, 0.1, 0.5, 2.0, 8.0]:
    n_ = Neurona(lr=lr, epocas=100).entrenar(Xtr, ytr)
    ax[0].plot(n_.historia["entrenamiento"], label=f"η = {lr}")
ax[0].set_title("Tasa de aprendizaje (lote completo)"); ax[0].set_xlabel("época"); ax[0].set_ylabel("pérdida"); ax[0].legend()
for lote, nombre in [(None, "batch (todo)"), (64, "mini-batch 64"), (1, "estocástico (SGD)")]:
    n_ = Neurona(lr=0.05 if lote == 1 else 0.5, epocas=30, lote=lote).entrenar(Xtr, ytr)
    ax[1].plot(n_.historia["entrenamiento"], label=nombre)
ax[1].set_title("Tamaño de lote (30 épocas)"); ax[1].set_xlabel("época"); ax[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
- **η muy chica:** aprende lento y en 100 épocas no llega.
- **η muy grande:** da pasos que se pasan del mínimo. Con una sola neurona y entropía cruzada igual converge, pero empeora
  al principio.
- **Batch:** da un paso por época, estable pero lento.
- **SGD:** da un paso por ejemplo; llega rápido pero con ruido.
- **Mini-batch:** el punto medio.

## 7. Sobreajuste, regularización e inicialización

Para **provocar sobreajuste**, entreno un MLP grande (60 ocultas) con muy pocos datos: 2 posiciones de la partida.
Llega al 100 % en entrenamiento, es decir, lo memoriza, y en prueba queda mucho más bajo. La **regularización L2**
castiga los pesos grandes ($L + \lambda\sum w^2$). Abajo se compara con la otra solución: **más datos**.
""")

py(r"""
CRUDAS = ["brillo", "contraste", "bordes", "clara"]
Xt_c, yt_c = xy(prueba, CRUDAS)
filas = []
for n_img, l2 in [(2, 0.0), (2, 0.1), (2, 0.5), (len(tr_img), 0.0)]:
    Xs, ys = xy(entrenamiento[entrenamiento.imagen.isin(tr_img[:n_img])], CRUDAS)
    m = MLP(ocultas=60, epocas=6000, lr=0.5, l2=l2).entrenar(Xs, ys)
    filas.append({"posiciones de entrenamiento": n_img, "L2 (λ)": l2,
                  "suma |pesos|": np.abs(m.W1).sum().round(1),
                  "exactitud entrenamiento": np.mean(m.predecir(Xs) == ys).round(3),
                  "exactitud prueba": np.mean(m.predecir(Xt_c) == yt_c).round(3)})
pd.DataFrame(filas)
""")

md(r"""
L2 achica los pesos y la red memoriza menos. Un λ moderado mejora **apenas** la prueba, y uno grande la empeora porque
la red ya no puede ajustarse (subajuste). El problema de fondo no es que la red sea demasiado flexible: 2 posiciones no
muestran suficientes casos. Lo que cierra la brecha es entrenar con **más posiciones**. La regularización ayuda cuando el
modelo es más complejo que lo que piden los datos, y no reemplaza a datos representativos.
""")

md(r"""
**Mala inicialización.** Si todos los pesos del MLP empiezan en **cero**, las neuronas ocultas calculan lo mismo y reciben el
mismo gradiente: nunca se diferencian. La red se comporta como una sola neurona, o peor. Con inicialización aleatoria
(Xavier) cada neurona oculta aprende algo distinto.
""")

py(r"""
for inicio in ["ceros", "xavier"]:
    m = MLP(ocultas=6, inicio=inicio).entrenar(Xp, yp)
    print(f"inicio {inicio:7s}: exactitud en el tablero escolar {np.mean(m.predecir(Xe) == ye):.3f}, "
          f"neuronas ocultas distintas: {np.unique(m.W1.round(6), axis=1).shape[1]} de {m.ocultas}")
""")

md(r"""
### Red poco profunda frente a profunda, con Dropout (Keras)

Con Keras (incluido en Colab) comparo **una neurona**, una red **poco profunda** (1 capa oculta) y una **profunda** (3 capas
ocultas con **Dropout** y **L2**). Si esta celda no corre fuera de Colab, se puede saltar.
""")

py(r"""
try:
    import tensorflow as tf
    from tensorflow import keras
    tf.random.set_seed(0)
    media, desv = Xtr.mean(0), Xtr.std(0) + 1e-9
    norm = lambda X: (X - media) / desv
    def modelo(capas, dropout=0.0, l2=0.0):
        m = keras.Sequential([keras.Input((Xtr.shape[1],))])
        for unidades in capas:
            m.add(keras.layers.Dense(unidades, activation="relu", kernel_regularizer=keras.regularizers.l2(l2)))
            if dropout:
                m.add(keras.layers.Dropout(dropout))
        m.add(keras.layers.Dense(1, activation="sigmoid"))
        m.compile(optimizer=keras.optimizers.Adam(0.01), loss="binary_crossentropy", metrics=["accuracy"])
        return m
    filas = []
    for nombre, m in [("una neurona", modelo([])), ("poco profunda (16)", modelo([16])),
                      ("profunda (32-16-8) + Dropout + L2", modelo([32, 16, 8], dropout=0.2, l2=1e-3))]:
        h = m.fit(norm(Xtr), ytr, validation_data=(norm(Xva), yva), epochs=60, batch_size=64, verbose=0)
        filas.append({"modelo": nombre, "parámetros": m.count_params(),
                      "exactitud prueba": round(m.evaluate(norm(Xte), yte, verbose=0)[1], 3)})
    display(pd.DataFrame(filas))
except ImportError:
    print("TensorFlow no está instalado aquí: esta comparación se corre en Colab.")
""")

md(r"""
Con estas 4 entradas, las redes más grandes mejoran a la neurona sola **en unos pocos puntos**: el MLP de la sección 7,
entrenado con todas las posiciones, llega a ~0,93 contra ~0,87–0,89. El salto grande lo dieron las entradas, que
llevaron a la neurona de ~0,57 a ~0,92. El techo lo pone lo que miden las 4 entradas. Para ir más allá hay que darle a la
red **la imagen completa de la casilla** y no 4 números: eso es una red convolucional, el tema del 3er parcial.

## 8. Sin etiquetas: mapa autoorganizado (SOM)

Una SOM es una grilla de neuronas que aprende **sin etiquetas**. Por cada casilla gana la neurona cuyos pesos más se
parecen a sus entradas (la *neurona ganadora*), y esa neurona y sus vecinas se acercan un poco a la casilla. Al final,
casillas parecidas caen en zonas cercanas del mapa. Las etiquetas solo se usan después, para colorear el mapa y ver si la
SOM separó sola vacías, blancas y negras.
""")

py(r"""
def entrenar_som(X, lado=8, iteraciones=3000, semilla=0):
    rng = np.random.default_rng(semilla)
    pesos = rng.normal(0, 1, (lado, lado, X.shape[1]))
    gi, gj = np.meshgrid(np.arange(lado), np.arange(lado), indexing="ij")
    for t in range(iteraciones):
        x = X[rng.integers(len(X))]
        d = ((pesos - x) ** 2).sum(-1)
        i, j = np.unravel_index(d.argmin(), d.shape)               # neurona ganadora
        radio = lado / 2 * np.exp(-3 * t / iteraciones)            # el vecindario se achica con el tiempo
        tasa = 0.5 * np.exp(-3 * t / iteraciones)
        vecindad = np.exp(-((gi - i) ** 2 + (gj - j) ** 2) / (2 * radio ** 2))
        pesos += tasa * vecindad[..., None] * (x - pesos)
    return pesos

def ganadora(pesos, x):
    return np.unravel_index(((pesos - x) ** 2).sum(-1).argmin(), pesos.shape[:2])

som_cols = ["brillo_rel", "contraste_rel", "bordes_rel"]
Xsom = partida[som_cols].values
Xsom = (Xsom - Xsom.mean(0)) / Xsom.std(0)
pesos = entrenar_som(Xsom)
celdas = [ganadora(pesos, x) for x in Xsom]
mapa_som = pd.DataFrame(celdas, columns=["i", "j"]).assign(pieza=partida.pieza.values)
mayoria = mapa_som.groupby(["i", "j"]).pieza.agg(lambda s: s.value_counts().idxmax())
pureza = mapa_som.groupby(["i", "j"]).pieza.agg(lambda s: s.value_counts(normalize=True).iloc[0])
colores = {"vacia": 0, "blanca": 1, "negra": 2}
img = np.full((8, 8), np.nan)
for (i, j), p in mayoria.items():
    img[i, j] = colores[p]
plt.figure(figsize=(4, 4)); plt.imshow(img, cmap=plt.matplotlib.colors.ListedColormap(["lightgray", "gold", "black"]), vmin=0, vmax=2)
plt.title("SOM 8x8: tipo de casilla más común por neurona\n(gris vacía, amarillo blanca, negro negra)"); plt.axis("off"); plt.show()
print("Pureza media de las neuronas (fracción de su tipo más común):", (pureza * mapa_som.groupby(["i", "j"]).size() / len(mapa_som)).sum().round(3))
""")

md(r"""
Sin ver ninguna etiqueta, la SOM ordena las casillas:
- las **vacías** ocupan casi toda la mitad izquierda del mapa;
- las **piezas negras** quedan en el borde derecho;
- las **piezas blancas** quedan entre unas y otras, y varias de sus neuronas comparten casillas vacías.

Es el mismo caso difícil que encontró la neurona: una pieza blanca se parece a una casilla vacía.

## 9. Generalización: los datos tienen que parecerse al uso real

Una prueba adicional: entreno **solo con las 15 fotos en posición inicial** y pruebo en las posiciones de la partida.
""")

py(r"""
Xf, yf = xy(fotos)
Xpa, ypa = xy(partida)
solo_fotos = Neurona(epocas=500).entrenar(Xf, yf)
print("Entrenada con posición inicial, probada en la partida:", np.mean(solo_fotos.predecir(Xpa) == ypa).round(3))
print("Entrenada con el inicio de las partidas, probada en el final:", np.mean(neurona.predecir(Xte, umbral) == yte).round(3))
""")

md(r"""
Baja mucho. En las fotos iniciales las piezas solo están en 4 filas, la cámara estaba en otro lado y las fotos son de otra
resolución que el video de la app. La neurona aprendió ese caso particular. Por eso registré una partida real con la app:
**los datos de entrenamiento tienen que cubrir los casos que la red va a ver**.

## 10. Demostración: de la foto al mapa de ocupación

Tomo una posición de prueba y muestro qué casillas marca la neurona como ocupadas, al lado de la posición real.
""")

py(r"""
def mapa(df_imagen, modelo):
    X, y = xy(df_imagen)
    return modelo.predecir(X, umbral).reshape(8, 8), y.reshape(8, 8)

imagen = te_img[len(te_img) // 2]
pred_m, real_m = mapa(partida[partida.imagen == imagen], neurona)
partida_carpeta, archivo = imagen.split("/")
ruta = Path("partidas") / partida_carpeta / "dataset" / archivo   # la imagen, si está junto al notebook
fig, ax = plt.subplots(1, 3 if ruta.exists() else 2, figsize=(11, 3.8))
if len(ax) == 3:
    ax[0].imshow(plt.imread(ruta), cmap="gray"); ax[0].set_title("tablero enderezado"); ax = ax[1:]
for a, m, titulo in [(ax[0], real_m, "real (FEN)"), (ax[1], pred_m, "neurona")]:
    a.imshow(m, cmap="Greens", vmin=0, vmax=1.4)
    a.set_xticks(range(8)); a.set_xticklabels(list("abcdefgh")); a.set_yticks(range(8)); a.set_yticklabels(range(8, 0, -1))
    a.set_title(titulo)
for f, c in zip(*np.where(pred_m != real_m)):
    ax[1].add_patch(plt.Rectangle((c - .5, f - .5), 1, 1, fill=False, ec="red", lw=2))
plt.suptitle(f"{imagen}: {int((pred_m == real_m).sum())}/64 casillas bien (rojo = error)"); plt.tight_layout(); plt.show()
""")

md(r"""
## 11. Conclusiones

- **Una sola neurona sigmoide**, con 4 entradas bien elegidas, distingue casillas ocupadas de vacías en posiciones reales de
  partida que nunca vio (exactitud, F1 y AUC en la sección 5).
- **El tipo de entrada decide más que el tamaño de la red.** Con brillo y color el problema es un **XOR** y una neurona no
  puede resolverlo (0,57). Con contraste, bordes y normalización por foto sí puede (0,92 en el otro tablero). Una capa
  oculta agrega solo 3 a 6 puntos más.
- **La normalización por foto** permite generalizar a **otro tablero**: entrenada con el profesional, funciona en el escolar.
- **Los datos tienen que parecerse al uso real:** entrenada solo con la posición inicial, empeora en la partida.
- **Límites:** piezas blancas sobre casillas claras, sombras de lámpara y piezas recostadas sobre la casilla vecina.

**Hacia el 3er parcial:** dejar de calcular 4 números a mano y darle a una **red convolucional** la imagen de la casilla,
con *transfer learning* (MobileNetV2 o Teachable Machine), para reconocer también **qué pieza** es (12 clases). Las
imágenes ya están etiquetadas por la app. Con la secuencia de posiciones, una **LSTM** puede ayudar a validar jugadas.
""")


def notebook():
    celdas = []
    for tipo, texto in CELDAS:
        c = {"cell_type": tipo, "metadata": {}, "source": texto.splitlines(keepends=True)}
        if tipo == "code":
            c.update(outputs=[], execution_count=None)
        celdas.append(c)
    return {"cells": celdas, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}}


salida = Path(__file__).parent / "neurona_casilla_ocupada.ipynb"
salida.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{salida.name}: {len(CELDAS)} celdas")

if "--probar" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import os
    os.chdir(Path(__file__).parent)
    espacio = {"display": print}
    for i, (tipo, texto) in enumerate(CELDAS):
        if tipo != "code":
            continue
        lineas = texto.rstrip().splitlines()
        # en Jupyter la ultima expresion se muestra: aca se imprime
        ultima = lineas[-1]
        if lineas and not ultima.startswith((" ", "\t", "plt.", "print", "#")) and "=" not in ultima.split("(")[0]:
            lineas[-1] = f"print({ultima})"
        exec("\n".join(lineas), espacio)
        print(f"--- celda {i} ok")
