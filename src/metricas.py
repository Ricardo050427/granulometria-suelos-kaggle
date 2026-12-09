"""Métrica oficial de evaluación (Wasserstein / EMD) y postprocesamiento físico de curvas.

En granulometría, las etiquetas representan la función de distribución acumulada (CDF)
en 11 tamices espaciados logarítmicamente (de 0.002 mm a 200 mm, paso Δlog10 = 0.5).
La distancia de Wasserstein 1D (EMD) entre dos curvas acumuladas equivale al área
absoluta entre ambas curvas a lo largo del eje logarítmico de tamaño de grano.
"""

import numpy as np

from src.datos import TAMICES_MM

# Coordenadas logarítmicas de los 11 tamices (espaciadas ~0.5 entre sí, rango total = 5.0)
LOG_TAMICES = np.log10(np.asarray(TAMICES_MM, dtype=float))
RANGO_LOG = float(LOG_TAMICES[-1] - LOG_TAMICES[0])


def proyectar_curva_valida(curvas: np.ndarray, fijar_ultimo_100: bool = True) -> np.ndarray:
    """Garantiza que toda curva predicha cumpla las restricciones físicas del problema:
    1. Valores acotados en [0, 100].
    2. Monotonicidad no decreciente de izquierda a derecha (tamiz fino -> tamiz grueso).
    3. Último tamiz (200 mm) igual a 100.0 (en entrenamiento 24/24 muestras cumplen esto).

    Acepta un vector 1D (11,) o una matriz 2D (n_muestras, 11).
    """
    arr = np.asarray(curvas, dtype=float).copy()
    era_1d = arr.ndim == 1
    if era_1d:
        arr = arr[np.newaxis, :]

    # 1. Acotar al rango válido [0, 100]
    arr = np.clip(arr, 0.0, 100.0)

    # 2. Imponer monotonicidad no decreciente a lo largo de los 11 tamices
    arr = np.maximum.accumulate(arr, axis=1)

    # 3. En 200 mm todo el suelo de entrenamiento (24/24) pasa al 100%
    if fijar_ultimo_100:
        arr[:, -1] = 100.0

    return arr[0] if era_1d else arr


def emd_curva_individual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula la distancia de Wasserstein 1D (EMD) normalizada en escala log10(mm)
    para una sola muestra de suelo (dos vectores de longitud 11 en [0, 100]).

    Fórmula: integral trapezoidal de |F_true(u) - F_pred(u)| du / (u_max - u_min),
    donde u = log10(diametro_mm). Menor es mejor (0.0 = predicción exacta).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape or yt.shape[-1] != len(LOG_TAMICES):
        raise ValueError(f"Se esperaban vectores de longitud {len(LOG_TAMICES)}, se recibió {yt.shape} y {yp.shape}.")

    diff_abs = np.abs(yt - yp)
    area = float(np.trapezoid(diff_abs, LOG_TAMICES))
    return area / RANGO_LOG


def evaluar_emd(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    """Calcula la EMD promedio sobre un conjunto de muestras (N, 11)."""
    yt = np.asarray(Y_true, dtype=float)
    yp = np.asarray(Y_pred, dtype=float)
    if yt.ndim == 1:
        return emd_curva_individual(yt, yp)

    errores = [emd_curva_individual(yt[i], yp[i]) for i in range(len(yt))]
    return float(np.mean(errores))


def evaluar_mae_curvas(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    """Calcula el error absoluto medio (MAE) simple sobre los 11 tamices como referencia auxiliar."""
    yt = np.asarray(Y_true, dtype=float)
    yp = np.asarray(Y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))
