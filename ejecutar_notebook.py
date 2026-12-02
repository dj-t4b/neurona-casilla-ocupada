# Ejecuta neurona_casilla_ocupada.ipynb completo y guarda las salidas (tablas y graficos) dentro del notebook.
# Uso (con el entorno del proyecto): .venv\Scripts\python.exe ejecutar_notebook.py
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

aqui = Path(__file__).parent
ruta = aqui / (sys.argv[1] if len(sys.argv) > 1 else "neurona_casilla_ocupada.ipynb")
nb = nbformat.read(ruta, as_version=4)
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(aqui)}}).execute()
nbformat.write(nb, ruta)
errores = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
print(f"{ruta.name}: {sum(c.cell_type == 'code' for c in nb.cells)} celdas de codigo ejecutadas, {len(errores)} errores")
