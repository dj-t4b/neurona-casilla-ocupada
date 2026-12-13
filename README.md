# Una neurona que ve si una casilla de ajedrez está ocupada

Proyecto del 2do parcial de Redes Neuronales (SIS-415). Una neurona artificial, escrita desde cero con numpy, decide si una casilla de un tablero real fotografiado está **ocupada o vacía**.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dj-t4b/neurona-casilla-ocupada/blob/main/neurona_casilla_ocupada.ipynb)

En Colab: *Entorno de ejecución → Ejecutar todas*. La primera celda descarga los datos de este repositorio.

## 3er parcial: red convolucional

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dj-t4b/neurona-casilla-ocupada/blob/main/cnn_casilla_ocupada.ipynb)

`cnn_casilla_ocupada.ipynb`: una CNN que mira la imagen de la casilla en lugar de 4 números calculados a mano. Con las mismas posiciones de prueba logra exactitud 0,959 (la neurona, 0,847), F1 0,947 y AUC 0,985. Además compara SimpleRNN, LSTM y GRU para detectar qué casillas cambiaron en cada jugada, y elige la jugada legal más probable con python-chess (más del 80 % de jugadas correctas). `armar_notebook_3p.py` genera el notebook.

### Examen final: seis partidas y una señal nueva

`partidas/` suma 4 partidas nuevas (`grande_2`, `grande_3`, `escolar_2`, `escolar_3`), con fotos a color además de los tableros enderezados. Las pruebas están en `experimentos/` y se corren desde la carpeta raíz del repositorio:

| Script | Qué prueba | Resultado |
|---|---|---|
| `proto_ocup6.py ocup6.npz` | La CNN de casilla ocupada entrenada con 2 partidas frente a 6 (división cronológica 50/10/40) | En las partidas nuevas sube de 0,78 a 0,97 |
| `proto_ocup7.py ocup7.npz` | Lo mismo, pero sin las posiciones corregidas en la web | Empeora (0,91 a 0,94), así que se entrena con todo |
| `proto_jugada.py ocup6.npz` | Elegir la jugada legal sumando el cambio de apariencia de cada casilla a la ocupación | De 0,864 a 0,909 (66 jugadas) |
| `proto_jugada2.py ocup6.npz` | Color de la pieza y búsqueda en haz de 5 secuencias | Jugada a jugada no cambia; encadenadas, de 0,46 a 0,65 |
| `proto_jugada3.py ocup6.npz` | Ajuste de pesos de las señales y hojas con los errores | Sin mejora; los errores coinciden con fotos casi iguales |
| `proto_jugada4.py ocup6.npz` | Separar las posiciones corregidas en la web | Sin ellas, 46 de 46 jugadas correctas |
| `proto_color.py`, `proto_calib2.py` | Tipo de pieza con fotos a color y calibración durante la partida | Cerca de 0,95 en general, 0,30 en la pieza recién movida |

`proto_ocup6.py` (o `proto_ocup7.py`) debe correrse primero, porque los `proto_jugada*` leen el archivo `.npz` que genera. Requiere `tensorflow`, `keras`, `python-chess`, `numpy` y `Pillow`. `Informe_Examen_Final_RN.pdf` y `Presentacion_Examen_Final_RN.pptx` resumen los resultados; `figuras_3p/` tiene sus figuras. La sección 8 de `cnn_casilla_ocupada.ipynb` repite el reentrenamiento con 6 partidas y la señal de apariencia.

## Contenido
- `neurona_casilla_ocupada.ipynb`: el notebook completo, ya ejecutado, con las salidas guardadas.
- `datos_casillas.csv`: 7.296 casillas etiquetadas. Vienen de 15 fotos en posición inicial y de 2 partidas registradas con la app del proyecto de grado.
- `partidas/`: los tableros enderezados de cada jugada, con su posición en notación FEN.
- `figuras/`: los gráficos del informe.
- `Informe_Neurona_Casilla_Ocupada.pdf`: el informe.
- `armar_notebook.py`: genera el notebook. `ejecutar_notebook.py`: lo ejecuta y guarda las salidas.
- `dataset_app.py`, `exportar_datos.py`, `recortar_casillas.py`: extraen las características y arman el CSV. Las 15 fotos originales no están en el repositorio, así que estos scripts no se pueden volver a correr desde aquí.

## Resultados (posiciones de prueba que la neurona no vio)
Exactitud 0,87 · Recall 0,95 · F1 0,85 · AUC 0,96
