"""
Archivo para extraer atributos visuales de las fotos
- Quedan guaradados en datos/procesados

Salida por split (train/test):
  - atributos_{split}.npz  -> X (n_fotos, 236)
  - fotos_{split}.csv      -> sample_id, foto, phone, camara, ppm por foto
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.atributos import atributos_foto, nombre_atributos
from src.config import DIR_DATOS_PROCESADOS
from src.datos import construir_catalogo_imagenes
from src.preprocesamiento import cargar_tabla_ppm


def extraer_split(split: str, gris: bool = False) -> None:
    catalogo = construir_catalogo_imagenes(split)
    tabla = cargar_tabla_ppm()
    sufijo = "_gris" if gris else ""
    vectores, filas = [], []
    for i, fila in enumerate(catalogo.itertuples(), start=1):
        v, meta = atributos_foto(Path(fila.ruta), tabla, gris=gris)
        vectores.append(v)
        filas.append(
            {
                "sample_id": fila.sample_id,
                "foto": fila.archivo,
                "phone": fila.phone,
                "camara": meta["camara"],
                "ppm_efectivo": meta["ppm_efectivo"],
            }
        )
        if i % 20 == 0 or i == len(catalogo):
            print(f"  {split}: {i}/{len(catalogo)} fotos", flush=True)

    X = np.stack(vectores)
    df = pd.DataFrame(filas)
    DIR_DATOS_PROCESADOS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DIR_DATOS_PROCESADOS / f"atributos_{split}{sufijo}.npz", X=X)
    df.to_csv(DIR_DATOS_PROCESADOS / f"fotos_{split}{sufijo}.csv", index=False)
    pd.DataFrame(X, columns=nombre_atributos()).to_csv(
        DIR_DATOS_PROCESADOS / f"atributos_{split}{sufijo}.csv", index=False
    )
    print(f"{split}{sufijo}: X={X.shape} -> {DIR_DATOS_PROCESADOS}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--gris"]
    splits = args or ["train", "test"]
    for s in splits:
        extraer_split(s, gris="--gris" in sys.argv)
