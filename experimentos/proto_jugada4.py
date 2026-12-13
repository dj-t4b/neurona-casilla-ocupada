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
import collections
def corregidas(n):   # pngs con más de una línea en el registro: posiciones corregidas en la web
    pre = next(datos_p for datos_p in [posiciones(f"partidas/{n}/dataset")])[0][0].name[:3]
    lin = open(f"partidas/{n}/dataset/{pre}.txt", encoding="utf-8").read().split("\n")
    cnt = collections.Counter(l.split("\t")[0] for l in lin if l.strip())
    return {k for k, v in cnt.items() if v > 1}
for color in (False, True):
    todas, limpias = [], []
    for n in NUEVAS:
        pos = posiciones(f"partidas/{n}/dataset"); malas = corregidas(n); tab, _ = datos[n]
        for i in range(int(.6 * len(tab)), len(tab)):
            ok = max(candidatas(tab[i - 1], evidencias(n, i), color), key=lambda t: t[0])[2] == tab[i].board_fen()
            todas.append(ok)
            if pos[i - 1][0].name not in malas and pos[i][0].name not in malas:
                limpias.append(ok)
    print(f"color={color}: todas {np.mean(todas):.3f} ({sum(todas)}/{len(todas)}) | sin posiciones corregidas en la web {np.mean(limpias):.3f} ({sum(limpias)}/{len(limpias)})")
