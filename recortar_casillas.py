# Endereza el tablero con las 4 esquinas y lo corta en 64 casillas.
# Uso: python recortar_casillas.py  -> genera fotos/_grid_<n>.jpg para revisar la cuadricula
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path

DIR = Path(__file__).parent / "fotos"
LADO = 800  # tablero enderezado de 800x800 (casillas de 100 px)

# Esquinas marcadas a mano en la imagen vista a 2000 px de ancho (se escalan solas).
# Orden: arriba-izq (a1), abajo-izq (h1), abajo-der (h8), arriba-der (a8).
# Filas de la imagen = columnas a..h (arriba->abajo); columnas = filas 1..8 (izq->der).
ESQUINAS = {
    "inicial_1.jpg": [(670, 172), (660, 934), (1715, 867), (1430, 162)],
    "inicial_2.jpg": [(706, 208), (644, 934), (1810, 900), (1554, 194)],
    "inicial_3.jpg": [(668, 123), (683, 1001), (1654, 923), (1483, 97)],
    # tablero grande, variando la iluminacion (4-5 natural, 6 poca luz/reflejos, 7 oscuro, 8-9 lampara lateral)
    "grande_luz_4.jpg": [(680, 112), (570, 895), (1612, 893), (1495, 100)],
    "grande_luz_5.jpg": [(655, 118), (550, 920), (1650, 922), (1505, 118)],
    "grande_luz_6.jpg": [(640, 130), (520, 905), (1600, 905), (1495, 125)],
    "grande_luz_7.jpg": [(600, 135), (430, 915), (1625, 915), (1460, 130)],
    "grande_luz_8.jpg": [(597, 107), (515, 901), (1578, 868), (1385, 102)],
    "grande_luz_9.jpg": [(670, 120), (550, 910), (1690, 910), (1508, 115)],
    # tablero escolar (rojo/crema, el del perfil de grado), variando la iluminacion
    "escolar_luz_1.jpg": [(598, 95), (517, 962), (1657, 968), (1503, 93)],
    "escolar_luz_2.jpg": [(540, 145), (432, 963), (1565, 940), (1395, 140)],
    "escolar_luz_3.jpg": [(620, 190), (555, 985), (1598, 950), (1420, 168)],
    "escolar_luz_4.jpg": [(570, 105), (505, 985), (1565, 965), (1440, 110)],
    "escolar_luz_5.jpg": [(700, 165), (665, 925), (1620, 920), (1500, 150)],
    "escolar_luz_6.jpg": [(625, 170), (575, 910), (1525, 905), (1385, 170)],
}


def _ajuste_eje(perfiles, paridades):
    """Busca desfase o y tamano s de casilla que mejor explican el patron claro/oscuro.
    perfiles: lista de perfiles de brillo 1D; paridades: fase esperada de cada perfil.
    s se limita a 70-115 px para no confundir la cuadricula con otra de distinto tamano."""
    mejor = (-1e9, 0, 100)
    pos = np.arange(LADO)
    for s in np.arange(70, 115.5, 0.5):
        for o in np.arange(-60, 61, 1):
            celda = np.floor((pos - o) / s)
            dentro = (celda >= 0) & (celda < 8)
            if dentro.sum() < 6 * s:
                continue
            sc = 0.0
            for perf, par in zip(perfiles, paridades):
                signo = np.where((celda + par) % 2 == 1, 1.0, -1.0)  # +1 casilla clara
                sc += np.mean((perf[dentro] - perf[dentro].mean()) * signo[dentro])
            if sc > mejor[0]:
                mejor = (sc, o, s)
    return mejor[1], mejor[2]


def _bordes(perfil, lo, hi):
    """Posiciones de los bordes entre casillas: picos del cambio de brillo."""
    d = np.abs(np.convolve(np.diff(perfil), np.ones(5) / 5, "same"))
    return [i for i in range(max(lo, 6), min(hi, len(d) - 6))
            if d[i] == d[i - 6:i + 7].max() and d[i] > d[lo:hi].mean() * 1.5]


def _ajuste_proyectivo(bordes):
    """Ajusta e(k) = (a k + b) / (c k + 1): posicion del borde k (0..8) en el tablero enderezado.
    Prueba qué indice le corresponde al primer borde y descarta picos falsos (ruido, letras)."""
    mejor = None
    for k0 in (0, 1, 2):
        pts = []
        for e in bordes:  # asignar indices consecutivos saltando picos demasiado cercanos
            if pts and e - pts[-1][1] < 55:
                continue
            pts.append((k0 + len(pts), e))
        pts = [p for p in pts if p[0] <= 8]
        for _ in range(3):  # quitar el peor punto si se aleja mucho
            k = np.array([p[0] for p in pts], float); e = np.array([p[1] for p in pts], float)
            A = np.column_stack([k, np.ones_like(k), -k * e])
            a, b, c = np.linalg.lstsq(A, e, rcond=None)[0]
            res = np.abs((a * k + b) / (c * k + 1) - e)
            if res.max() < 8 or len(pts) <= 5:
                break
            pts.pop(int(res.argmax()))
        e0, e8 = b, (8 * a + b) / (8 * c + 1)
        # las esquinas marcadas a mano estan cerca: el borde 0 cae cerca de 0 y el 8 cerca de 800
        if -50 < e0 < 80 and LADO - 100 < e8 < LADO + 100 and (mejor is None or res.mean() < mejor[0]):
            mejor = (res.mean(), a, b, c)
    if mejor is None:  # p. ej. sombras largas que imitan bordes: confiar en las esquinas manuales
        print("  aviso: no se pudo afinar la cuadricula, se usan las esquinas manuales")
        return lambda k: 100.0 * k
    _, a, b, c = mejor
    return lambda k: (a * k + b) / (c * k + 1)


def enderezar(nombre, ajustar=True):
    img = Image.open(DIR / nombre).convert("RGB")
    s = img.width / 2000
    quad = [c * s for p in ESQUINAS[nombre] for c in p]
    t = img.transform((LADO, LADO), Image.QUAD, quad, Image.BICUBIC)
    if not ajustar:
        return t
    g = np.asarray(t.convert("L"), float)
    # Eje vertical: bordes en las franjas de las filas 3-6 (vacias en la posicion inicial)
    perf_y = np.mean([np.abs(np.diff(g[:, r * 100 + 25:r * 100 + 75].mean(1))) for r in range(2, 6)], 0)
    by = _bordes(np.cumsum(np.r_[0, perf_y]), 0, LADO)  # picos del cambio medio de las 4 franjas
    fy = _ajuste_proyectivo(by)
    # Eje horizontal: bordes entre las filas 2|3 ... 6|7, donde no hay piezas que tapen
    perf_x = np.mean([np.abs(np.diff(g[f * 100 + 30:f * 100 + 70, :].mean(0))) for f in range(8)], 0)
    bx = _bordes(np.cumsum(np.r_[0, perf_x]), 150, 650)
    # los bordes x ya caen cerca de multiplos de 100: ajuste lineal e = a k + b con k = round(e/100)
    k = np.array([round(e / 100) for e in bx], float); e = np.array(bx, float)
    ok = np.abs(e - 100 * k) < 30
    a, b = np.polyfit(k[ok], e[ok], 1)
    fx = lambda kk: a * kk + b
    # Remuestrear: la casilla k del resultado ocupa [k*100, (k+1)*100) en cada eje
    arr = np.asarray(t)
    u = np.arange(LADO) / 100.0
    ys = np.clip(np.round(fy(u)).astype(int), 0, LADO - 1)
    xs = np.clip(np.round(fx(u)).astype(int), 0, LADO - 1)
    return Image.fromarray(arr[ys][:, xs])


if __name__ == "__main__":
    for nombre in ESQUINAS:
        t = enderezar(nombre)
        d = ImageDraw.Draw(t)
        for i in range(9):
            d.line([(i * 100, 0), (i * 100, LADO)], fill=(0, 255, 0), width=2)
            d.line([(0, i * 100), (LADO, i * 100)], fill=(0, 255, 0), width=2)
        t.save(DIR / f"_grid_{nombre}")
