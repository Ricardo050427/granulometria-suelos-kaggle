"""Pipeline de línea base (Baseline) con escala física normalizada (ppm_efectivo).

Extrae un conjunto compacto e interpretable de atributos de textura/frecuencia
invariantes a iluminación sobre recortes a escala física común (mm/píxel),
entrena Regresión Ridge dentro de la validación por grupos sin fuga y genera
archivos `submission.csv` verificados contra el formato oficial de Kaggle.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.datos import COLUMNAS_TAMICES, cargar_sample_submission
from src.metricas import proyectar_curva_valida
from src.validacion import (
    agregar_y_evaluar_por_muestra,
    iterar_folds_fotos,
    iterar_logo_fotos,
)


def recortar_escala_fisica(
    ruta_img: str | Path,
    ppm_efectivo: float,
    lado_mm: float = 60.0,
    salida_px: int = 256,
) -> np.ndarray:
    """Recorta una ventana central de `lado_mm x lado_mm` físicos y la ajusta a `salida_px x salida_px`.

    Devuelve una matriz 2D en escala de grises normalizada (media 0, desviación 1)
    para reducir el cambio de brillo y contraste entre cámaras Android e iPhone.
    """
    with Image.open(ruta_img) as img:
        gris = img.convert("L")
        w, h = gris.size
        lado_px = min(int(round(lado_mm * ppm_efectivo)), w, h)
        left = (w - lado_px) // 2
        top = (h - lado_px) // 2
        recorte = gris.crop((left, top, left + lado_px, top + lado_px))
        recorte = recorte.resize((salida_px, salida_px), Image.Resampling.BILINEAR)
        arr = np.asarray(recorte, dtype=np.float32)

    # normalizacion fotometrica por foto para reducir cambios de brillo y contraste entre camaras
    std = float(arr.std())
    if std > 1e-6:
        arr = (arr - float(arr.mean())) / std
    else:
        arr = arr - float(arr.mean())
    return arr


def extraer_atributos_basicos(
    ruta_img: str | Path,
    ppm_efectivo: float,
    lado_mm: float = 60.0,
    salida_px: int = 256,
) -> np.ndarray:
    """Extrae 16 atributos físicos de textura y frecuencia espacial de una fotografía:
    - 8 bandas radiales de energía del espectro de Fourier 2D (FFT):
      granos finos concentran energía en altas frecuencias; gravas en bajas frecuencias.
    - 4 energías de Laplaciano multiescala (sigma = 1, 2, 4, 8 px): bordes a distintas escalas.
    - 4 varianzas locales en bloques (tamaños 4, 8, 16, 32 px): rugosidad a distintas escalas.
    """
    arr = recortar_escala_fisica(ruta_img, ppm_efectivo, lado_mm=lado_mm, salida_px=salida_px)
    n = arr.shape[0]

    # espectro radial de fourier en 8 anillos logaritmicos
    ventana = np.outer(np.hanning(n), np.hanning(n))
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(arr * ventana))) ** 2
    cy, cx = n // 2, n // 2
    yy, xx = np.ogrid[:n, :n]
    radios = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    bordes_r = np.geomspace(1.0, n / 2.0, num=9)
    energia_fft = []
    for r0, r1 in zip(bordes_r[:-1], bordes_r[1:]):
        mascara = (radios >= r0) & (radios < r1)
        energia_fft.append(float(np.log1p(fft_mag[mascara].mean())))

    # normalizar el perfil espectral para enfocarnos en la distribucion relativa de escalas
    fft_arr = np.asarray(energia_fft, dtype=np.float64)
    fft_arr = fft_arr - fft_arr.mean()

    # energia de bordes con laplaciano a 4 escalas gaussianas
    energia_lap = []
    for sigma in (1.0, 2.0, 4.0, 8.0):
        suavizada = gaussian_filter(arr, sigma=sigma)
        resp = laplace(suavizada)
        energia_lap.append(float(np.log1p(np.mean(resp ** 2))))

    # rugosidad local usando desviacion estandar promedio en bloques de distinto tamano
    rugosidad = []
    for b in (4, 8, 16, 32):
        bloques = arr.reshape(n // b, b, n // b, b)
        stds = bloques.std(axis=(1, 3))
        rugosidad.append(float(stds.mean()))

    return np.concatenate([fft_arr, np.asarray(energia_lap), np.asarray(rugosidad)])


def construir_matriz_atributos(catalogo: pd.DataFrame, lado_mm: float = 60.0) -> np.ndarray:
    """Extrae la matriz de atributos (N_fotos, 16) para todas las fotos de un catálogo."""
    filas = [
        extraer_atributos_basicos(row["ruta"], float(row["ppm_efectivo"]), lado_mm=lado_mm)
        for _, row in catalogo.iterrows()
    ]
    return np.vstack(filas)


def evaluar_ridge_cv(
    X_fotos: np.ndarray,
    catalogo_train: pd.DataFrame,
    etiquetas: pd.DataFrame,
    alpha: float = 50.0,
) -> dict:
    """Evalúa Regresión Ridge en 6-Fold Group CV y LOGO (24 folds) sin fuga de datos.

    El StandardScaler se ajusta estrictamente dentro de cada fold de entrenamiento.
    """
    etq_por_id = etiquetas.set_index("sample_id")[COLUMNAS_TAMICES]
    Y_fotos = etq_por_id.loc[catalogo_train["sample_id"]].to_numpy(dtype=float)

    def _correr_esquema(iterador):
        oof = np.zeros_like(Y_fotos)
        for _, idx_tr, idx_va in iterador:
            modelo = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ])
            modelo.fit(X_fotos[idx_tr], Y_fotos[idx_tr])
            oof[idx_va] = modelo.predict(X_fotos[idx_va])
        emd, df_oof = agregar_y_evaluar_por_muestra(
            catalogo_train["sample_id"], oof, etiquetas, proyectar=True
        )
        return emd, df_oof

    emd_6f, df_oof_6f = _correr_esquema(iterar_folds_fotos(catalogo_train, etiquetas, n_splits=6))
    emd_logo, df_oof_logo = _correr_esquema(iterar_logo_fotos(catalogo_train))

    return {
        "alpha": alpha,
        "emd_6fold": emd_6f,
        "emd_logo": emd_logo,
        "oof_6fold": df_oof_6f,
        "oof_logo": df_oof_logo,
    }


def predecir_test_ridge(
    X_train: np.ndarray,
    catalogo_train: pd.DataFrame,
    etiquetas: pd.DataFrame,
    X_test: np.ndarray,
    catalogo_test: pd.DataFrame,
    alpha: float = 50.0,
) -> pd.DataFrame:
    """Entrena Ridge con todas las 24 muestras de entrenamiento y predice las 10 muestras de prueba."""
    etq_por_id = etiquetas.set_index("sample_id")[COLUMNAS_TAMICES]
    Y_fotos = etq_por_id.loc[catalogo_train["sample_id"]].to_numpy(dtype=float)

    modelo = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])
    modelo.fit(X_train, Y_fotos)
    preds_fotos = modelo.predict(X_test)

    df_preds = pd.DataFrame(preds_fotos, columns=COLUMNAS_TAMICES)
    df_preds["sample_id"] = catalogo_test["sample_id"].to_numpy()
    df_agg = df_preds.groupby("sample_id", sort=False)[COLUMNAS_TAMICES].mean().reset_index()
    df_agg[COLUMNAS_TAMICES] = proyectar_curva_valida(df_agg[COLUMNAS_TAMICES].to_numpy())
    return df_agg


def guardar_y_validar_submission(df_preds_muestras: pd.DataFrame, ruta_salida: str | Path) -> pd.DataFrame:
    """Alinea las predicciones al orden oficial de sample_submission.csv, valida integridad y guarda el CSV."""
    plantilla = cargar_sample_submission()
    orden_oficial = plantilla[["sample_id"]]

    sub = orden_oficial.merge(df_preds_muestras[["sample_id"] + COLUMNAS_TAMICES], on="sample_id", how="left")
    valores = sub[COLUMNAS_TAMICES].to_numpy(dtype=float)

    # verificaciones obligatorias antes de subir a kaggle
    assert sub.shape == plantilla.shape, f"Forma incorrecta: {sub.shape} vs {plantilla.shape}"
    assert list(sub.columns) == list(plantilla.columns), "Columnas no coinciden con sample_submission.csv"
    assert (sub["sample_id"].values == plantilla["sample_id"].values).all(), "Orden de sample_id incorrecto"
    assert not np.isnan(valores).any(), "Se detectaron valores NaN en el archivo de envío"
    assert valores.min() >= 0.0 and valores.max() <= 100.0, "Valores fuera de rango [0, 100]"
    assert (np.diff(valores, axis=1) >= -1e-9).all(), "Curva no monótona detectada en submission"

    ruta = Path(ruta_salida)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(ruta, index=False)
    return sub
