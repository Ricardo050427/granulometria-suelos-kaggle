"""Estrategia de validación sin fuga de información (data leakage).

Hallazgos del EDA (01-exploracion.ipynb) que definen este módulo:
1. Hay 127 fotos repartidas en solo 24 muestras (sample_id): JAMÁS se pueden mezclar
   fotos de una misma muestra entre entrenamiento y validación.
2. En prueba todas las cámaras son nuevas (iPhone 14 y 16) respecto a entrenamiento
   (Motorola y Samsung).
3. Las predicciones se evalúan a nivel de MUESTRA (agregando todas las fotos de un
   mismo sample_id antes de calcular la EMD), igual que en sample_submission.csv.
"""

from typing import Iterator
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from src.config import SEMILLA
from src.datos import COLUMNAS_TAMICES
from src.metricas import evaluar_emd, proyectar_curva_valida


def asignar_folds_muestras(etiquetas: pd.DataFrame, n_splits: int = 6, semilla: int = SEMILLA) -> pd.DataFrame:
    """Asigna un número de fold (0..n_splits-1) a cada una de las 24 muestras de entrenamiento.

    Usa estratificación por cuantiles de '% de finos (< 0.063 mm)' para asegurar que
    cada fold contenga una mezcla balanceada de suelos finos, intermedios y gruesos.
    """
    df = etiquetas[["sample_id", "0.063"]].copy().reset_index(drop=True)
    # 4 estratos de 6 muestras cada uno (desde muy gruesos hasta muy finos)
    n_bins = min(4, len(df) // n_splits)
    estratos = pd.qcut(df["0.063"], q=n_bins, labels=False)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semilla)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, estratos)):
        df.loc[val_idx, "fold"] = fold_idx

    return df[["sample_id", "fold"]]


def iterar_folds_fotos(
    catalogo_train: pd.DataFrame,
    etiquetas: pd.DataFrame,
    n_splits: int = 6,
    semilla: int = SEMILLA,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Genera (fold_idx, idx_train_fotos, idx_val_fotos) garantizando 0 fuga por sample_id.

    Todas las fotos de una misma muestra caen exclusivamente en train o en validación.
    """
    mapa_folds = asignar_folds_muestras(etiquetas, n_splits=n_splits, semilla=semilla)
    folds_por_foto = catalogo_train[["sample_id"]].merge(mapa_folds, on="sample_id", how="left")["fold"].to_numpy()

    for fold_idx in range(n_splits):
        idx_val = np.where(folds_por_foto == fold_idx)[0]
        idx_train = np.where(folds_por_foto != fold_idx)[0]

        # Verificación defensiva: intersección de sample_id debe ser estrictamente vacía
        sids_tr = set(catalogo_train.iloc[idx_train]["sample_id"])
        sids_va = set(catalogo_train.iloc[idx_val]["sample_id"])
        assert sids_tr.isdisjoint(sids_va), f"Fuga de datos detectada en fold {fold_idx}!"

        yield fold_idx, idx_train, idx_val


def iterar_logo_fotos(catalogo_train: pd.DataFrame) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Validación Leave-One-Group-Out (24 folds): deja 1 muestra completa fuera cada vez.

    Ideal para modelos clásicos rápidos (Ridge, RF, LightGBM) porque aprovecha 23/24 muestras.
    """
    logo = LeaveOneGroupOut()
    grupos = catalogo_train["sample_id"].to_numpy()
    for idx_train, idx_val in logo.split(catalogo_train, groups=grupos):
        sample_val = str(grupos[idx_val[0]])
        yield sample_val, idx_train, idx_val


def agregar_y_evaluar_por_muestra(
    sample_ids_fotos: pd.Series | np.ndarray,
    preds_fotos: np.ndarray,
    etiquetas: pd.DataFrame,
    proyectar: bool = True,
) -> tuple[float, pd.DataFrame]:
    """Agrega predicciones a nivel de foto promediándolas por sample_id y calcula la EMD oficial.

    Devuelve:
      - emd_score: EMD promedio sobre las muestras evaluadas (menor es mejor)
      - df_pred_muestras: DataFrame con la curva predicha final por cada sample_id
    """
    df_preds = pd.DataFrame(preds_fotos, columns=COLUMNAS_TAMICES)
    df_preds["sample_id"] = np.asarray(sample_ids_fotos)

    # Promediar las predicciones de todas las fotos de la misma muestra
    df_agg = df_preds.groupby("sample_id", sort=True)[COLUMNAS_TAMICES].mean().reset_index()

    if proyectar:
        df_agg[COLUMNAS_TAMICES] = proyectar_curva_valida(df_agg[COLUMNAS_TAMICES].to_numpy())

    # Emparejar con las etiquetas reales en el mismo orden de sample_id
    merged = df_agg.merge(etiquetas[["sample_id"] + COLUMNAS_TAMICES], on="sample_id", suffixes=("_pred", "_true"))
    cols_pred = [f"{c}_pred" for c in COLUMNAS_TAMICES]
    cols_true = [f"{c}_true" for c in COLUMNAS_TAMICES]

    emd = evaluar_emd(merged[cols_true].to_numpy(), merged[cols_pred].to_numpy())
    return emd, df_agg
