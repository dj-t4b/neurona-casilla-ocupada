# Elegir la jugada legal combinando evidencias, en las jugadas de prueba (último 40 %) de las 4 partidas nuevas.
#   ocupación : probabilidad de cambio de ocupación de la red de 6 partidas (lo que hace el sistema hoy)
#   apariencia: cuánto cambió la base de cada casilla entre una foto y la siguiente; una casilla de origen que se ve igual
#               que antes indica que la pieza no se movió, y una captura cambia la apariencia aunque no la ocupación
#   pieza     : el tipo de pieza que se ve en la casilla de destino, calibrado con las posiciones ya registradas
import sys, itertools, numpy as np, chess
from PIL import Image
sys.path.insert(0, ".")
from dataset_app import posiciones
PX, TIPOS = 40, "PNBRQK"
NUEVAS = ["grande_2", "grande_3", "escolar_2", "escolar_3"]
prob = np.load(sys.argv[1])

def cargar(n):
    pos = posiciones(f"partidas/{n}/dataset")
    fotos = []
    for ruta, fen, lado, mov in pos:
        im = Image.open(str(ruta).replace(".png", "_color.jpg")).resize((480, 480), Image.BILINEAR)
        g = np.asarray(im, dtype=np.float32); fotos.append((g - g.mean((0, 1))) / g.std((0, 1)))
    return pos, fotos

def base(g, f, c):        # mitad de la casilla del lado de la cámara: donde apoya la pieza
    return g[(2 + f) * PX + 4:(3 + f) * PX - 4, (2 + c) * PX + 20:(3 + c) * PX - 2]
def recorte(g, f, c):     # casilla + cabeza (2 casillas hacia la izquierda), para el tipo de pieza
    return g[(2 + f) * PX - 7:(2 + f) * PX + 47:2, (2 + c) * PX - 80:(2 + c) * PX + 50:2].ravel()
def fc(sq):
    return 7 - chess.square_rank(sq), chess.square_file(sq)
def contenido(b):         # qué hay en cada casilla (orden fila 0 = rank 8)
    return [str(b.piece_at(chess.square(c, 7 - f))) for f in range(8) for c in range(8)]

def cambio_apariencia(g0, g1):
    return np.array([np.log(np.mean((base(g1, f, c) - base(g0, f, c)) ** 2) + 1e-6) for f in range(8) for c in range(8)])

# --- calibrar apariencia -> probabilidad de cambio (regresión logística de 1 variable, con la parte de entrenamiento)
datos = {n: cargar(n) for n in NUEVAS}
xs, ys = [], []
for n, (pos, fotos) in datos.items():
    for i in range(1, int(.5 * len(pos))):
        if pos[i][3] or pos[i - 1][3]:
            continue
        xs.append(cambio_apariencia(fotos[i - 1], fotos[i]))
        ys.append(np.array(contenido(chess.Board(pos[i][1]))) != np.array(contenido(chess.Board(pos[i - 1][1]))))
xs, ys = np.concatenate(xs), np.concatenate(ys).astype(float)
mu, sd = xs.mean(), xs.std()
z = (xs - mu) / sd
w, b0 = 0.0, 0.0
for _ in range(20000):
    p = 1 / (1 + np.exp(-(w * z + b0)))
    w -= 0.5 * np.mean((p - ys) * z); b0 -= 0.5 * np.mean(p - ys)
w, b0 = w / sd, b0 - w * mu / sd   # de vuelta a la escala original
print(f"apariencia: {len(ys)} casillas de entrenamiento, {ys.mean():.1%} cambian; w={w:.2f} b={b0:.2f}")

def log_pieza(g, sq, tipo, color, refs):
    """log P(tipo | lo que se ve en sq), con los 5 vecinos más parecidos del mismo color entre las piezas ya registradas"""
    Rx, Ri = refs
    m = Ri[:, 1] == color
    x = recorte(g, *fc(sq))
    d = ((Rx[m] - x) ** 2).sum(1)
    votos = np.bincount(Ri[m][np.argsort(d)[:5], 0], minlength=6)
    return np.log((votos[tipo] + 0.5) / (5 + 3))

resultados = {k: [] for k in ("ocupación", "ocupación + apariencia", "ocupación + pieza", "las tres")}
falsos = {k: 0 for k in resultados}
for n, (pos, fotos) in datos.items():
    P = prob[n]
    refs_x, refs_i = [], []
    for i in range(len(pos)):
        if i >= int(.6 * len(pos)) and not pos[i][3] and not pos[i - 1][3]:
            previa = chess.Board(pos[i - 1][1]); real = chess.Board(pos[i][1]).board_fen()
            pc = P[i] * (1 - P[i - 1]) + (1 - P[i]) * P[i - 1]
            pa = 1 / (1 + np.exp(-(w * cambio_apariencia(fotos[i - 1], fotos[i]) + b0)))
            antes = np.array(contenido(previa)); ocup0 = antes != "None"
            refs = (np.array(refs_x), np.array(refs_i))
            jugadas, puntos = list(previa.legal_moves), {k: [] for k in resultados}
            if not any((previa.push(j), previa.board_fen() == real, previa.pop())[1] for j in jugadas):
                pass   # el cambio real no es una jugada legal desde la posición registrada: no se evalúa
            else:
                for j in jugadas:
                    pieza = previa.piece_at(j.from_square); color = int(pieza.color)
                    previa.push(j); despues = np.array(contenido(previa)); ok = previa.board_fen() == real; previa.pop()
                    co = (despues != "None") != ocup0; ca = despues != antes
                    so = (co * np.log(np.clip(pc, 1e-6, 1)) + ~co * np.log(np.clip(1 - pc, 1e-6, 1))).sum()
                    sa = (ca * np.log(np.clip(pa, 1e-6, 1)) + ~ca * np.log(np.clip(1 - pa, 1e-6, 1))).sum()
                    tipo = (j.promotion or pieza.piece_type) - 1
                    sp = log_pieza(fotos[i], j.to_square, tipo, color, refs)
                    for k, v in (("ocupación", so), ("ocupación + apariencia", so + sa), ("ocupación + pieza", so + sp), ("las tres", so + sa + sp)):
                        puntos[k].append((v, ok, j))
                for k in resultados:
                    v, ok, j = max(puntos[k], key=lambda t: t[0])
                    resultados[k].append(ok)
                    if k == "ocupación + apariencia" and not ok:
                        jr = next(x for x in jugadas if (previa.push(x), previa.board_fen() == real, previa.pop())[1])
                        print(f"  error {n} {pos[i][0].name}: eligió {previa.san(j)}, fue {previa.san(jr)}")
                    if not ok and str(chess.Board(pos[i][1]).piece_at(j.from_square)) == str(previa.piece_at(j.from_square)):
                        falsos[k] += 1   # eligió mover una pieza que en realidad siguió en su casilla
        if not pos[i][3]:   # la posición ya registrada pasa a ser referencia para reconocer piezas
            for sq, pz in chess.Board(pos[i][1]).piece_map().items():
                refs_x.append(recorte(fotos[i], *fc(sq))); refs_i.append((pz.piece_type - 1, int(pz.color)))

for k, v in resultados.items():
    print(f"{k:24s} jugada correcta {np.mean(v):.3f} ({sum(v)}/{len(v)}) | errores con la pieza aún en su casilla: {falsos[k]}")
