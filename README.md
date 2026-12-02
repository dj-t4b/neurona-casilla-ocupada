# Una neurona que ve si una casilla de ajedrez está ocupada

Proyecto del 2do parcial de Redes Neuronales (SIS-415). Una neurona artificial, escrita desde cero con numpy, decide si una casilla de un tablero real fotografiado está **ocupada o vacía**.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dj-t4b/neurona-casilla-ocupada/blob/main/neurona_casilla_ocupada.ipynb)

En Colab: *Entorno de ejecución → Ejecutar todas*. La primera celda descarga los datos de este repositorio.

## 3er parcial: red convolucional

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dj-t4b/neurona-casilla-ocupada/blob/main/cnn_casilla_ocupada.ipynb)

`cnn_casilla_ocupada.ipynb`: una CNN que mira la imagen de la casilla en lugar de 4 números calculados a mano. Con las mismas posiciones de prueba logra exactitud 0,959 (la neurona, 0,847), F1 0,947 y AUC 0,985. Además compara SimpleRNN, LSTM y GRU para detectar qué casillas cambiaron en cada jugada, y elige la jugada legal más probable con python-chess (más del 80 % de jugadas correctas). `armar_notebook_3p.py` genera el notebook.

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
