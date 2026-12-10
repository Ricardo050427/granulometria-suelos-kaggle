"""Atributos visuales (color, LBP, Gabor, FFT) agregados de parches a muestra."""

from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern

from src.preprocesamiento import (
    cargar_imagen,
    cargar_tabla_ppm,
    extraer_parches,
    preprocesar_foto,
)

# LBP uniforme: 8 puntos a radio 1 -> histograma de 59 bins
LBP_PUNTOS = 8
LBP_RADIO = 1
LBP_BINS = 59

GABOR_KSIZE = 21
GABOR_SIGMA = 4.0
GABOR_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GABOR_LAMBDAS = (4.0, 8.0)

FFT_BINS = 16


def _stats_canal(x: np.ndarray) -> list[float]:
    """Media, desviación estándar y asimetría de un canal aplanado."""
    v = x.astype(np.float64).ravel()
    media = v.mean()
    std = v.std()
    sesgo = float(((v - media) ** 3).mean() / (std**3 + 1e-8))
    return [float(media), float(std), sesgo]


def atributos_color(parche: np.ndarray) -> list[float]:
    """Estadísticas de color en RGB, HSV y Lab (9 valores por espacio = 27)."""
    rgb = parche[..., ::-1]  # BGR->RGB por si acaso, pero ya venimos de PIL
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    out: list[float] = []
    for img in (rgb, hsv, lab):
        for c in range(3):
            out.extend(_stats_canal(img[..., c]))
    return out


def atributos_lbp(parche: np.ndarray) -> list[float]:
    """Histograma normalizado de LBP uniforme sobre el canal de gris."""
    gris = cv2.cvtColor(parche, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gris, LBP_PUNTOS, LBP_RADIO, method="uniform")
    hist, _ = np.histogram(lbp, bins=LBP_BINS, range=(0, LBP_BINS), density=True)
    return hist.astype(np.float64).tolist()


def atributos_gabor(parche: np.ndarray) -> list[float]:
    """Media y desviación de la respuesta a filtros de Gabor (4 orientaciones x 2 escalas)."""
    gris = cv2.cvtColor(parche, cv2.COLOR_RGB2GRAY).astype(np.float32)
    out: list[float] = []
    for lam in GABOR_LAMBDAS:
        for theta in GABOR_ANGLES:
            kernel = cv2.getGaborKernel(
                (GABOR_KSIZE, GABOR_KSIZE),
                GABOR_SIGMA,
                theta,
                lam,
                0.5,
                0.0,
                ktype=cv2.CV_32F,
            )
            r = cv2.filter2D(gris, cv2.CV_32F, kernel)
            out.append(float(r.mean()))
            out.append(float(r.std()))
    return out


def atributos_fft(parche: np.ndarray) -> list[float]:
    """Perfil radial de potencia del espectro 2D, en bines logarítmicos."""
    gris = cv2.cvtColor(parche, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gris -= gris.mean()  # quitar DC
    F = np.abs(np.fft.fftshift(np.fft.fft2(gris))) ** 2
    h, w = F.shape
    yy, xx = np.indices(F.shape)
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    r_max = r.max()
    bordes = np.geomspace(1.0, r_max, FFT_BINS + 1)
    idx = np.clip(np.digitize(r, bordes) - 1, 0, FFT_BINS - 1)
    potencias = np.bincount(idx.ravel(), weights=F.ravel(), minlength=FFT_BINS)
    conteos = np.bincount(idx.ravel(), minlength=FFT_BINS).clip(min=1)
    perfil = potencias / conteos
    # log1p para comprimir la dinámica (cae varias órdenes de magnitud)
    return np.log1p(perfil).tolist()


def atributos_parches(imagen: np.ndarray) -> np.ndarray:
    """(n_parches, n_atributos) para todos los parches de una imagen normalizada."""
    parches = extraer_parches(imagen)
    if parches.size == 0:
        return np.empty((0, 0))
    filas = [
        atributos_color(p) + atributos_lbp(p) + atributos_gabor(p) + atributos_fft(p)
        for p in parches
    ]
    return np.asarray(filas, dtype=np.float64)


def atributos_foto(
    ruta: Path,
    tabla: pd.DataFrame | None = None,
    ppm_destino: float | None = None,
    gris: bool = False,
) -> tuple[np.ndarray, dict]:
    """Vector de atributos de una foto (media y std de parches) + metadatos."""
    tabla = tabla if tabla is not None else cargar_tabla_ppm()
    kwargs = {"ppm_destino": ppm_destino} if ppm_destino is not None else {}
    arr, info = preprocesar_foto(Path(ruta), tabla, gris=gris, **kwargs)
    X = atributos_parches(arr)
    if X.size == 0:
        raise ValueError(f"La foto {ruta} no produce ningún parche ({arr.shape}).")
    vector = np.concatenate([X.mean(axis=0), X.std(axis=0)])
    meta = {"camara": info.camara, "ppm_csv": info.ppm_csv, "ppm_efectivo": info.ppm_efectivo}
    return vector, meta


def nombre_atributos() -> list[str]:
    """Nombres de columnas del vector por foto (media + desviación)."""
    base = (
        [f"color_{esp}_{canal}_{est}" for esp in ("rgb", "hsv", "lab") for canal in range(3)
         for est in ("media", "std", "sesgo")]
        + [f"lbp_{i}" for i in range(LBP_BINS)]
        + [f"gabor_{j}" for j in range(len(GABOR_LAMBDAS) * len(GABOR_ANGLES) * 2)]
        + [f"fft_{i}" for i in range(FFT_BINS)]
    )
    n = len(base)
    return base + [f"{c}_std" for c in base]


def atributos_muestras(
    catalogo: pd.DataFrame,
    tabla: pd.DataFrame | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Un vector por muestra (promedio de sus fotos) + df con una fila por foto.

    `catalogo` viene de `src.datos.construir_catalogo_imagenes`.
    Devuelve (X_muestras, df_fotos): X es (n_muestras, 236).
    """
    tabla = tabla if tabla is not None else cargar_tabla_ppm()
    vectors, meta_rows = [], []
    for _, fila in catalogo.iterrows():
        v, _ = atributos_foto(Path(fila["ruta"]), tabla)
        vectors.append(v)
        meta_rows.append({"sample_id": fila["sample_id"], "foto": fila["archivo"]})
    X = np.stack(vectors)
    df_fotos = pd.DataFrame(meta_rows)
    df_fotos["vector_idx"] = range(len(meta_rows))

    muestra_idx = catalogo["sample_id"].to_numpy()
    samples = pd.unique(muestra_idx)
    X_muestras = np.stack([X[muestra_idx == s].mean(axis=0) for s in samples])
    return X_muestras, df_fotos
