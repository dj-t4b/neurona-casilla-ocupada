# Ideas 2 y 3 sobre la elección de la jugada legal, en la parte de prueba (último 40 %) de las 4 partidas nuevas.
#   color : en cada casilla que la jugada cambia y deja ocupada, debe verse una pieza del color esperado
#           (en una captura el color de la casilla de destino se invierte)
#   beam  : en vez de decidir cada jugada sola, se guardan las 5 secuencias más probables y se decide al final
#           (búsqueda en haz, versión práctica de Viterbi). Aquí los errores se arrastran, como en la app real.
import sys, numpy as np, chess
from PIL import Image
sys.path.insert(0, ".")
from dataset_app import posiciones
PX = 40
NUEVAS = ["grande_2", "grande_3", "escolar_2", "escolar_3"]
prob = np.load(sys.argv[1])

def tablero_real(fen, mov):   # FEN con las correcciones manuales aplicadas
    b = chess.Board(fen)
    for (f0, c0), (f1, c1) in mov:
        p = b.remove_piece_at(chess.square(c0, 7 - f0)); b.set_piece_at(chess.square(c1, 7 - f1), p)
    return b

def cargar(n):
    pos = posiciones(f"partidas/{n}/dataset")
    fotos = []
    for ruta, fen, lado, mov in pos:
        im = Image.open(str(ruta).replace(".png", "_color.jpg")).resize((480, 480), Image.BILINEAR)
        g = np.asarray(im, dtype=np.float32); fotos.append((g - g.mean((0, 1))) / g.std((0, 1)))
    return [tablero_real(fen, mov) for _, fen, _, mov in pos], fotos

base = lambda g, f, c: g[(2 + f) * PX + 4:(3 + f) * PX - 4, (2 + c) * PX + 20:(3 + c) * PX - 2]
recorte = lambda g, f, c: g[(2 + f) * PX - 7:(2 + f) * PX + 47:2, (2 + c) * PX - 80:(2 + c) * PX + 50:2].ravel()
CAS = [(f, c) for f in range(8) for c in range(8)]
def contenido(b):
    return np.array([str(b.piece_at(chess.square(c, 7 - f))) for f, c in CAS])
def apariencia(g0, g1):
    return np.array([np.log(np.mean((base(g1, f, c) - base(g0, f, c)) ** 2) + 1e-6) for f, c in CAS])

datos = {n: cargar(n) for n in NUEVAS}
# apariencia -> probabilidad de cambio, ajustada con la parte de entrenamiento (igual que antes)
xs, ys = [], []
for n, (tab, fotos) in datos.items():
    for i in range(1, int(.5 * len(tab))):
        xs.append(apariencia(fotos[i - 1], fotos[i])); ys.append(contenido(tab[i]) != contenido(tab[i - 1]))
xs, ys = np.concatenate(xs), np.concatenate(ys).astype(float)
mu, sd = xs.mean(), xs.std(); z = (xs - mu) / sd; w = b0 = 0.0
for _ in range(20000):
    p = 1 / (1 + np.exp(-(w * z + b0))); w -= .5 * np.mean((p - ys) * z); b0 -= .5 * np.mean(p - ys)
w, b0 = w / sd, b0 - w * mu / sd

L = lambda x: np.log(np.clip(x, 1e-6, 1))
def evidencias(n, i):
    """Por casilla: prob. de cambio de ocupación, de cambio de apariencia y de que la pieza sea blanca, en la foto i"""
    tab, fotos = datos[n]; P = prob[n]
    pc = P[i] * (1 - P[i - 1]) + (1 - P[i]) * P[i - 1]
    pa = 1 / (1 + np.exp(-(w * apariencia(fotos[i - 1], fotos[i]) + b0)))
    Rx, Rc = refs[n]
    pb = []
    for f, c in CAS:   # color: 7 vecinos más parecidos entre las piezas de la parte de entrenamiento
        d = ((Rx - recorte(fotos[i], f, c)) ** 2).sum(1)
        pb.append((Rc[np.argsort(d)[:7]].sum() + .5) / 8)
    return pc, pa, np.array(pb)

def candidatas(previa, ev, usar_color):
    pc, pa, pb = ev
    antes = contenido(previa); ocup0 = antes != "None"; out = []
    for j in previa.legal_moves:
        previa.push(j); despues = contenido(previa); fen = previa.board_fen(); previa.pop()
        co = (despues != "None") != ocup0; ca = despues != antes
        s = (co * L(pc) + ~co * L(1 - pc)).sum() + (ca * L(pa) + ~ca * L(1 - pa)).sum()
        if usar_color:   # casillas que cambian y quedan ocupadas: color esperado
            for k in np.flatnonzero(ca & (despues != "None")):
                s += L(pb[k]) if despues[k].isupper() else L(1 - pb[k])
        out.append((s, j, fen))
    return out

refs = {}
for n, (tab, fotos) in datos.items():
    Rx, Rc = [], []
    for i in range(int(.6 * len(tab))):   # lo ya registrado antes de la parte de prueba
        for sq, pz in tab[i].piece_map().items():
            Rx.append(recorte(fotos[i], 7 - chess.square_rank(sq), chess.square_file(sq))); Rc.append(int(pz.color))
    refs[n] = (np.array(Rx), np.array(Rc))

def decodificar(n, usar_color, haz):
    tab, _ = datos[n]; ini = int(.6 * len(tab))
    hip = [(0.0, tab[ini - 1].copy(), [])]   # (puntaje acumulado, tablero, fen tras cada jugada)
    for i in range(ini, len(tab)):
        ev = evidencias(n, i); nuevas = []
        for s0, b, camino in hip:
            for s, j, fen in candidatas(b, ev, usar_color):
                nb = b.copy(); nb.push(j); nuevas.append((s0 + s, nb, camino + [fen]))
        nuevas.sort(key=lambda t: -t[0]); hip = nuevas[:haz]
    camino = hip[0][2]
    return [camino[k] == tab[ini + k].board_fen() for k in range(len(camino))]

# ---- 1) errores con su foto  2) pesos de las señales ajustados con la parte de validación (50-60 %)
import functools
from PIL import ImageDraw
evidencias = functools.lru_cache(None)(evidencias)

def componentes(previa, ev):   # por jugada legal: (ocupación, apariencia, color, jugada, fen)
    pc, pa, pb = ev
    antes = contenido(previa); ocup0 = antes != "None"; out = []
    for j in previa.legal_moves:
        previa.push(j); despues = contenido(previa); fen = previa.board_fen(); previa.pop()
        co = (despues != "None") != ocup0; ca = despues != antes
        so = (co * L(pc) + ~co * L(1 - pc)).sum(); sa = (ca * L(pa) + ~ca * L(1 - pa)).sum()
        k = np.flatnonzero(ca & (despues != "None"))
        sc = sum(L(pb[x]) if despues[x].isupper() else L(1 - pb[x]) for x in k)
        out.append((so, sa, sc, j, fen))
    return out

def jugadas(parte):
    out = []
    for n in NUEVAS:
        tab, _ = datos[n]; k = len(tab)
        a, b = {"va": (int(.5 * k), int(.6 * k)), "te": (int(.6 * k), k)}[parte]
        for i in range(max(a, 1), b):
            out.append((n, i, componentes(tab[i - 1], evidencias(n, i)), tab[i].board_fen()))
    return out

def acierto(js, w):
    return np.mean([max(c, key=lambda t: w[0] * t[0] + w[1] * t[1] + w[2] * t[2])[4] == real for _, _, c, real in js])

va, te = jugadas("va"), jugadas("te")
print(f"validación {len(va)} jugadas, prueba {len(te)}")
grid = [(wo, wa, wc) for wo in (.25, .5, 1) for wa in (0, .25, .5, 1, 2) for wc in (0, .25, .5, 1, 2)]
res = sorted(((acierto(va, w), -abs(np.log(w[0])) - abs(np.log(w[1] + 1e-9)) * 0, w) for w in grid), reverse=True)
mejor_va = res[0][0]
empatados = [w for a, _, w in res if a == mejor_va]
print(f"mejor acierto en validación {mejor_va:.3f}, {len(empatados)} combinaciones empatadas")
# entre las empatadas, la más cercana a pesos iguales (evita elegir al azar con tan pocas jugadas)
w = min(empatados, key=lambda w: sum(abs(np.log((x + 1e-3) / 1)) for x in w))
for nombre, ww in (("pesos iguales, sin color", (1, 1, 0)), ("pesos iguales, con color", (1, 1, 1)), (f"pesos ajustados {w}", w)):
    print(f"{nombre:34s} validación {acierto(va, ww):.3f} | prueba {acierto(te, ww):.3f}")

# hoja con los errores en prueba (pesos iguales con color): foto antes, foto después; rojo = elegida, verde = real
errores = [(n, i, max(c, key=lambda t: t[0] + t[1] + t[2]), real) for n, i, c, real in te
           if max(c, key=lambda t: t[0] + t[1] + t[2])[4] != real]
def marcar(g, sqs):
    im = Image.fromarray(np.uint8(np.clip(g * 50 + 128, 0, 255))); d = ImageDraw.Draw(im)
    for sq, col in sqs:
        f, c = 7 - chess.square_rank(sq), chess.square_file(sq)
        d.rectangle([(2 + c) * PX, (2 + f) * PX, (3 + c) * PX, (3 + f) * PX], outline=col, width=3)
    return im
filas = []
for n, i, (_, _, _, j, _), real in errores:
    tab, fotos = datos[n]; previa = tab[i - 1]
    jr = next(x for x in previa.legal_moves if (previa.push(x), previa.board_fen() == real, previa.pop())[1])
    print(f"error {n} foto {i}: eligió {previa.san(j)}, fue {previa.san(jr)}")
    sqs = [(j.from_square, "red"), (j.to_square, "red"), (jr.from_square, "lime"), (jr.to_square, "lime")]
    a, b = marcar(fotos[i - 1], sqs), marcar(fotos[i], sqs)
    h = Image.new("RGB", (970, 480), "white"); h.paste(a, (0, 0)); h.paste(b, (490, 0))
    ImageDraw.Draw(h).text((5, 5), f"{n} {i}: elegida {previa.san(j)} (rojo), real {previa.san(jr)} (verde)", fill="yellow")
    filas.append(h)
for k in range(0, len(filas), 4):
    hoja = Image.new("RGB", (970, 490 * len(filas[k:k + 4])), "gray")
    for r, h in enumerate(filas[k:k + 4]): hoja.paste(h, (0, 490 * r))
    hoja.save(f"errores_{k // 4}.png")
