"""Carga y emparejamiento limpio de imágenes, etiquetas y escalas físicas (ppm).

Este módulo centraliza la lectura de los archivos en `datos/raw/` para que
todas las libretas y modelos trabajen exactamente con el mismo catálogo de fotos.
"""

from pathlib import Path
import re
import pandas as pd
from PIL import Image

from src.config import DIR_DATOS_RAW

# Los 11 tamaños de tamiz (en milímetros) que forman la curva granulométrica
COLUMNAS_TAMICES = [
    "0.002",
    "0.0063",
    "0.02",
    "0.063",
    "0.2",
    "0.63",
    "2",
    "6.3",
    "20",
    "63",
    "200",
]
TAMICES_MM = [float(c) for c in COLUMNAS_TAMICES]


def cargar_etiquetas() -> pd.DataFrame:
    """Carga las curvas granulométricas reales de las 24 muestras de entrenamiento."""
    return pd.read_csv(DIR_DATOS_RAW / "Training_labels_updated.csv")


def cargar_sample_submission() -> pd.DataFrame:
    """Carga la plantilla oficial de envío (10 muestras de prueba)."""
    return pd.read_csv(DIR_DATOS_RAW / "sample_submission.csv")


def cargar_ppm() -> pd.DataFrame:
    """Carga la tabla de resoluciones nativas y píxeles por milímetro (ppm) por cámara."""
    return pd.read_csv(DIR_DATOS_RAW / "ppm_updated.csv")


def _detectar_telefono(nombre_archivo: str) -> str:
    """Extrae el nombre estandarizado del teléfono a partir del nombre del archivo."""
    nombre_lower = nombre_archivo.lower()
    if "motorola_edge_60_fusion" in nombre_lower:
        return "Motorola Edge 60 Fusion"
    if "motorola_edge" in nombre_lower:
        return "Motorola Edge"
    if "samsung_a52" in nombre_lower:
        return "Samsung A52"
    if "iphone14" in nombre_lower or "iphone_14" in nombre_lower:
        return "iPhone 14"
    if "iphone16" in nombre_lower or "iphone_16" in nombre_lower:
        return "iPhone 16"
    raise ValueError(f"No se pudo identificar el teléfono en el archivo: {nombre_archivo}")


def _normalizar_texto_id(texto: str) -> str:
    """Normaliza tildes/diéresis y separadores para emparejar nombres de archivo con sample_id."""
    texto = texto.lower()
    texto = texto.replace("ü", "ue").replace("ä", "ae").replace("ö", "oe")
    texto = re.sub(r"[^a-z0-9]+", "", texto)
    return texto


def _extraer_sample_id_train(nombre_archivo: str, ids_validos: set[str]) -> str:
    """Obtiene el sample_id de entrenamiento desde nombres como 'Samsung_A52_H668_01.jpg'."""
    tallo = Path(nombre_archivo).stem
    for sid in ids_validos:
        if f"_{sid}_" in tallo or tallo.endswith(f"_{sid}"):
            return sid
    raise ValueError(f"No se encontró sample_id de entrenamiento en: {nombre_archivo}")


def _extraer_sample_id_test(nombre_archivo: str, mapa_normalizado: dict[str, str]) -> str:
    """Obtiene el sample_id de prueba limpiando prefijo de teléfono y sufijo '(1)'."""
    tallo = Path(nombre_archivo).stem
    # Quitar prefijo de cámara: iPhone14_, iPhone16_, iPhone_16_
    sin_prefijo = re.sub(r"^iPhone_?\d+_", "", tallo, flags=re.IGNORECASE)
    # Quitar sufijo opcional de número de foto: ' (1)', ' (2)', etc.
    sin_sufijo = re.sub(r"\s*\(\d+\)\s*$", "", sin_prefijo)
    clave = _normalizar_texto_id(sin_sufijo)
    if clave in mapa_normalizado:
        return mapa_normalizado[clave]
    raise ValueError(
        f"No se encontró sample_id de prueba para '{nombre_archivo}' "
        f"(limpio='{sin_sufijo}', clave='{clave}')"
    )


def construir_catalogo_imagenes(split: str) -> pd.DataFrame:
    """Construye un DataFrame con todas las fotos de 'train' o 'test' y sus metadatos físicos.

    Columnas devueltas:
      - sample_id: identificador oficial de la muestra de suelo
      - phone: modelo de celular estandarizado (coincide con ppm_updated.csv)
      - ruta: objeto Path a la imagen
      - archivo: nombre del archivo
      - width, height: resolución real de la imagen en disco (píxeles)
      - width_nativo, height_nativo: resolución nativa del celular según ppm_updated.csv
      - ppm_nativo: píxeles/mm originales de la cámara
      - factor_escala: razón entre lado mayor real y lado mayor nativo (detecta fotos recomprimidas)
      - ppm_efectivo: píxeles/mm reales de esta foto (ppm_nativo * factor_escala)
    """
    if split not in {"train", "test"}:
        raise ValueError("El parámetro 'split' debe ser 'train' o 'test'.")

    ppm_df = cargar_ppm().set_index("phone")

    if split == "train":
        carpeta = DIR_DATOS_RAW / "Training-All_Photos_updated"
        ids_validos = set(cargar_etiquetas()["sample_id"])
    else:
        carpeta = DIR_DATOS_RAW / "Test_All_Photos"
        ids_test = list(cargar_sample_submission()["sample_id"])
        mapa_normalizado = {_normalizar_texto_id(sid): sid for sid in ids_test}

    archivos = sorted(
        p for p in carpeta.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    registros = []
    for ruta in archivos:
        phone = _detectar_telefono(ruta.name)
        if split == "train":
            sample_id = _extraer_sample_id_train(ruta.name, ids_validos)
        else:
            sample_id = _extraer_sample_id_test(ruta.name, mapa_normalizado)

        with Image.open(ruta) as img:
            w_real, h_real = img.size

        info_cam = ppm_df.loc[phone]
        w_nat = int(info_cam["width"])
        h_nat = int(info_cam["height"])
        ppm_nat = float(info_cam["ppm"])

        # Usamos el lado mayor para que no importe si la foto está en vertical u horizontal
        factor_escala = max(w_real, h_real) / max(w_nat, h_nat)
        ppm_efectivo = ppm_nat * factor_escala

        registros.append(
            {
                "split": split,
                "sample_id": sample_id,
                "phone": phone,
                "archivo": ruta.name,
                "ruta": str(ruta),
                "width": w_real,
                "height": h_real,
                "width_nativo": w_nat,
                "height_nativo": h_nat,
                "ppm_nativo": ppm_nat,
                "factor_escala": round(factor_escala, 4),
                "ppm_efectivo": round(ppm_efectivo, 4),
            }
        )

    return pd.DataFrame(registros)
