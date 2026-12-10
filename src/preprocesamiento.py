"""Normaliza fotos a una escala física común (px/mm) usando ppm_updated.csv."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.config import DIR_DATOS_RAW

# ppm al que se normaliza todo (aprox. el de las fotos de entrenamiento ya reducidas)
PPM_DESTINO = 4.6
TAM_PARCHE = 256

# Prefijo del nombre de archivo -> columna `phone` de ppm_updated.csv.
# Se evalúan en orden: el primero que coincida gana (los más específicos primero).
PREFIJOS_CAMARA = [
    ("Motorola_Edge_60", "Motorola Edge 60 Fusion"),
    ("Motorola_Edge", "Motorola Edge"),
    ("Samsung", "Samsung A52"),
    ("iPhone14", "iPhone 14"),
    ("iPhone16", "iPhone 16"),
]


@dataclass(frozen=True)
class InfoFoto:
    camara: str
    ppm_csv: float
    ppm_efectivo: float


def cargar_tabla_ppm(ruta: Path | None = None) -> pd.DataFrame:
    """Lee ppm_updated.csv indexado por el nombre del celular."""
    ruta = ruta or DIR_DATOS_RAW / "ppm_updated.csv"
    return pd.read_csv(ruta).set_index("phone")


def _lado_largo(tam: tuple[int, int]) -> int:
    return max(tam)


def identificar_camara(nombre: str, tam: tuple[int, int], tabla: pd.DataFrame) -> str:
    """Cámara a partir del nombre del archivo; si no hay prefijo conocido
    (p. ej. `iPhone_...`), la deduce por la resolución de la foto."""
    for prefijo, celular in PREFIJOS_CAMARA:
        if nombre.startswith(prefijo):
            return celular
    # Respaldo: la cámara cuyo lado largo original coincide con la foto
    coincide = tabla[tabla[["width", "height"]].max(axis=1) == _lado_largo(tam)]
    if len(coincide) == 1:
        return coincide.index[0]
    raise ValueError(f"No se pudo identificar la cámara de {nombre!r} (tamaño {tam})")


def info_foto(ruta: Path, tabla: pd.DataFrame, tam: tuple[int, int] | None = None) -> InfoFoto:
    """Cámara y ppm efectivo de una foto (sin cargar los píxeles si se pasa `tam`)."""
    ruta = Path(ruta)
    if tam is None:
        with Image.open(ruta) as im:
            tam = im.size
    camara = identificar_camara(ruta.name, tam, tabla)
    fila = tabla.loc[camara]
    lado_original = max(fila["width"], fila["height"])
    ppm_efectivo = float(fila["ppm"]) * _lado_largo(tam) / lado_original
    return InfoFoto(camara, float(fila["ppm"]), ppm_efectivo)


def cargar_imagen(ruta: Path) -> Image.Image:
    """Abre la foto en RGB respetando la orientación EXIF."""
    with Image.open(ruta) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def normalizar_escala(
    imagen: Image.Image, ppm_efectivo: float, ppm_destino: float = PPM_DESTINO
) -> Image.Image:
    """Reescala para que 1 px equivalga a la misma distancia física en todas las fotos."""
    factor = ppm_destino / ppm_efectivo
    if abs(factor - 1.0) < 1e-3:
        return imagen
    nuevo = (max(1, round(imagen.width * factor)), max(1, round(imagen.height * factor)))
    # LANCZOS al reducir (antialias); BICUBIC al ampliar
    metodo = Image.LANCZOS if factor < 1 else Image.BICUBIC
    return imagen.resize(nuevo, metodo)


def balance_gris(imagen: np.ndarray) -> np.ndarray:
    """Normalización de color simple (gray-world): iguala la media de cada canal.

    Opcional: úsalo solo si en la validación por cámara mejora el EMD.
    """
    x = imagen.astype(np.float32)
    medias = x.reshape(-1, 3).mean(axis=0)
    x *= medias.mean() / np.maximum(medias, 1e-6)
    return np.clip(x, 0, 255).astype(np.uint8)


def extraer_parches(
    imagen: np.ndarray, tam: int = TAM_PARCHE, paso: int | None = None
) -> np.ndarray:
    """Parches cuadrados de `tam` px en rejilla; array (n, tam, tam, 3).

    Devuelve (0, ...) si la imagen es menor que `tam`.
    """
    paso = paso or tam
    alto, ancho = imagen.shape[:2]
    parches = [
        imagen[y : y + tam, x : x + tam]
        for y in range(0, alto - tam + 1, paso)
        for x in range(0, ancho - tam + 1, paso)
    ]
    if not parches:
        return np.empty((0, tam, tam, 3), dtype=imagen.dtype)
    return np.stack(parches)


def preprocesar_foto(
    ruta: Path,
    tabla: pd.DataFrame,
    ppm_destino: float = PPM_DESTINO,
    gris: bool = False,) -> tuple[np.ndarray, InfoFoto]:
    """Foto -> arreglo RGB uint8 en la escala común, junto con su info de cámara."""
    imagen = cargar_imagen(ruta)
    info = info_foto(ruta, tabla, tam=imagen.size)
    # exif_transpose puede girar la imagen, pero el lado largo no cambia
    arr = np.asarray(normalizar_escala(imagen, info.ppm_efectivo, ppm_destino))
    return (balance_gris(arr) if gris else arr), info
