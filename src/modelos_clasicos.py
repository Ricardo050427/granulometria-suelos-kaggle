"""Modelos clásicos de regresión para predecir curvas granulométricas.

Ridge, ElasticNet, RandomForest y ExtraTrees sobre los atributos visuales.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.config import DIR_DATOS_PROCESADOS, SEMILLA, fijar_semillas
from src.datos import COLUMNAS_TAMICES, cargar_etiquetas, construir_catalogo_imagenes
from src.linea_base import construir_matriz_atributos
from src.metricas import evaluar_mae_curvas
from src.validacion import agregar_y_evaluar_por_muestra, iterar_logo_fotos


def cargar_atributos(split: str = "train") -> tuple[np.ndarray, pd.DataFrame]:
    """Carga la matriz de atributos y el catálogo de fotos de un split
    Regresa:
      - X: arreglo (n_fotos, n_atributos) con los vectores visuales por foto
      - fotos: DataFrame con una fila por foto
    """
    if split not in {"train", "test"}:
        raise ValueError("El split debe ser 'train' o 'test'.")

    ruta_X = DIR_DATOS_PROCESADOS / f"atributos_{split}.npz"
    ruta_fotos = DIR_DATOS_PROCESADOS / f"fotos_{split}.csv"
    if not ruta_X.exists() or not ruta_fotos.exists():
        raise FileNotFoundError(
            f"Faltan atributos de '{split}'. Ejecuta primero: "
            f"uv run python src/extraer_atributos.py {split}"
        )

    X = np.load(ruta_X)["X"].astype(np.float64)
    fotos = pd.read_csv(ruta_fotos)

    if X.ndim != 2:
        raise ValueError(f"Se esperaba una matriz 2D en {ruta_X.name}, se obtuvo {X.shape}.")
    if len(X) != len(fotos):
        raise ValueError(
            f"Desalineación: X tiene {len(X)} filas y {ruta_fotos.name} tiene {len(fotos)}."
        )
    if not np.isfinite(X).all():
        raise ValueError(f"La matriz {ruta_X.name} contiene NaN o infinitos.")

    return X, fotos


def construir_objetivos(fotos: pd.DataFrame, etiquetas: pd.DataFrame) -> np.ndarray:
    """Expande las curvas de cada muestra a una fila por foto, en el orden de `fotos`.
    - Devuelve Y de forma (n_fotos, 11): cada foto hereda la curva real de su
    sample_id
    """
    curvas = etiquetas.set_index("sample_id")[COLUMNAS_TAMICES]
    faltantes = sorted(set(fotos["sample_id"]) - set(curvas.index))
    if faltantes:
        raise ValueError(f"Hay fotos sin etiqueta para estas muestras: {faltantes}.")

    Y = curvas.loc[fotos["sample_id"]].to_numpy(dtype=np.float64)
    if Y.shape != (len(fotos), len(COLUMNAS_TAMICES)):
        raise ValueError(f"Forma inesperada de Y: {Y.shape}.")
    return Y


def cargar_conjunto(split: str = "train"):
    """Carga X, Y  , catálogo de fotos y etiquetas de un split."""
    X, fotos = cargar_atributos(split)
    if split == "train":
        etiquetas = cargar_etiquetas()
        Y = construir_objetivos(fotos, etiquetas)
    else:
        etiquetas = None
        Y = None
    return X, Y, fotos, etiquetas


def crear_modelos() -> dict[str, BaseEstimator]:
    """
    Modelos a comparar
    """

    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "elasticnet": make_pipeline(
            StandardScaler(),
            MultiOutputRegressor(ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=5000)),
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, random_state=SEMILLA, n_jobs=-1
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2, random_state=SEMILLA, n_jobs=-1
        ),
    }


def evaluar_logo(
    modelo: BaseEstimator,
    X: np.ndarray,
    Y: np.ndarray,
    fotos: pd.DataFrame,
    etiquetas: pd.DataFrame,
) -> tuple[float, float, pd.DataFrame]:
    #Entrenar modelos con LeaveOneGroupOut

    oof = np.zeros_like(Y)
    for _, idx_train, idx_val in iterar_logo_fotos(fotos):
        modelo.fit(X[idx_train], Y[idx_train])
        oof[idx_val] = modelo.predict(X[idx_val])

    emd, tabla = agregar_y_evaluar_por_muestra(fotos["sample_id"], oof, etiquetas)

    reales = etiquetas.set_index("sample_id").loc[tabla["sample_id"], COLUMNAS_TAMICES]
    mae = evaluar_mae_curvas(reales.to_numpy(), tabla[COLUMNAS_TAMICES].to_numpy())
    return emd, mae, tabla


def comparar_modelos() -> pd.DataFrame:
    """Evalúa todos los modelos con LOGO y devuelve la tabla ordenada por EMD."""
    fijar_semillas()
    X, Y, fotos, etiquetas = cargar_conjunto("train")
    print(
        f"Fotos: {len(X)} | muestras: {fotos['sample_id'].nunique()} | "
        f"atributos: {X.shape[1]}"
    )

    filas = []
    for nombre, modelo in crear_modelos().items():
        emd, mae, _ = evaluar_logo(modelo, X, Y, fotos, etiquetas)
        filas.append({"modelo": nombre, "emd": emd, "mae": mae})
        print(f"  {nombre}: EMD={emd:.4f} | MAE={mae:.4f}", flush=True)

    return pd.DataFrame(filas).sort_values("emd").reset_index(drop=True)


def cargar_atributos_combinados() -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Concatena los 16 atributos de linea_base.py (Ricardo) con los 236 de atributos.py.

    Devuelve (X_comb, fotos, etiquetas). Verifica que ambas matrices estén en el
    mismo orden de fotos antes de concatenar.
    """
    catalogo = construir_catalogo_imagenes("train")
    X_ric = construir_matriz_atributos(catalogo)
    X_mio, fotos = cargar_atributos("train")
    if not (catalogo["archivo"].to_numpy() == fotos["foto"].to_numpy()).all():
        raise ValueError("Las matrices no están en el mismo orden de fotos.")
    X_comb = np.hstack([X_ric, X_mio])
    return X_comb, fotos, cargar_etiquetas()


def comparar_combinado() -> pd.DataFrame:
    """Evalúa Ridge y ElasticNet sobre los 252 atributos combinados (16 + 236)."""
    fijar_semillas()
    X, fotos, etiquetas = cargar_atributos_combinados()
    print(f"Atributos combinados: {X.shape}")

    candidatos = {
        "ridge_a0.1": make_pipeline(StandardScaler(), Ridge(alpha=0.1)),
        "ridge_a10": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "elasticnet": make_pipeline(
            StandardScaler(),
            MultiOutputRegressor(ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=5000)),
        ),
    }
    filas = []
    Y = construir_objetivos(fotos, etiquetas)
    for nombre, modelo in candidatos.items():
        emd, mae, _ = evaluar_logo(modelo, X, Y, fotos, etiquetas)
        filas.append({"modelo": nombre, "emd": emd, "mae": mae})
        print(f"  {nombre}: EMD={emd:.4f} | MAE={mae:.4f}", flush=True)
    return pd.DataFrame(filas).sort_values("emd").reset_index(drop=True)


def main() -> None:
    """Compara los modelos con LOGO e imprime el ranking final."""
    print("Evaluando modelos con LOGO (24 folds)...")
    tabla = comparar_modelos()
    print("\nResultados (menor EMD es mejor):")
    print(tabla.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
46
