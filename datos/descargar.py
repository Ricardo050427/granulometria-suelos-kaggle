"""Descarga y descomprime los datos de la competencia usando la API de Kaggle.

Requisitos previos:
1. Tener cuenta en Kaggle y aceptar las reglas en:
   https://www.kaggle.com/competitions/soil-grain-size-from-photos
2. Configurar tu autenticación de Kaggle con cualquiera de estas opciones:
   - Token nuevo (`KGAT_...`): guárdalo en `~/.kaggle/access_token` (en Windows:
     `C:\\Users\\<tu_usuario>\\.kaggle\\access_token` o `access_token.txt`),
     o en la variable de entorno `KAGGLE_API_TOKEN`.
   - Clave clásica (`kaggle.json`): colócala en `~/.kaggle/kaggle.json`
     (o define `KAGGLE_USERNAME` y `KAGGLE_KEY`).

Uso desde la raíz del proyecto:
    uv run python datos/descargar.py
"""

from pathlib import Path
import os
import sys
import zipfile

# Permite importar `src` al ejecutar este script directamente
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.config import COMPETENCIA_KAGGLE, DIR_DATOS_RAW


def verificar_credenciales() -> None:
    """Comprueba que existan credenciales de Kaggle antes de intentar descargar."""
    dir_kaggle = Path.home() / ".kaggle"
    archivos_credenciales = [
        dir_kaggle / "access_token",
        dir_kaggle / "access_token.txt",
        dir_kaggle / "kaggle.json",
    ]
    tiene_archivo = any(p.exists() for p in archivos_credenciales)
    tiene_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    tiene_token_env = bool(os.environ.get("KAGGLE_API_TOKEN"))

    if not tiene_archivo and not tiene_env and not tiene_token_env:
        raise FileNotFoundError(
            "No se encontraron credenciales de Kaggle.\n"
            f"Guarda tu token (KGAT_...) en: {dir_kaggle / 'access_token.txt'}\n"
            f"(o coloca 'kaggle.json' en: {dir_kaggle / 'kaggle.json'}).\n"
            "Puedes generarlo en Kaggle -> Settings -> API."
        )


def descargar_datos(forzar: bool = False) -> Path:
    """Descarga y descomprime el dataset de la competencia en datos/raw/."""
    verificar_credenciales()
    DIR_DATOS_RAW.mkdir(parents=True, exist_ok=True)

    ruta_zip = DIR_DATOS_RAW / f"{COMPETENCIA_KAGGLE}.zip"

    # Si ya hay archivos extraídos y no se pide forzar, evitamos descargar de nuevo
    archivos_existentes = [p for p in DIR_DATOS_RAW.iterdir() if p.name != ruta_zip.name]
    if archivos_existentes and not forzar:
        print(f"Los datos ya existen en: {DIR_DATOS_RAW}")
        print("Si deseas volver a descargarlos, ejecuta con --forzar.")
        return DIR_DATOS_RAW

    # Importamos Kaggle aquí para que primero corra nuestro mensaje claro de credenciales
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    print(f"Descargando competencia '{COMPETENCIA_KAGGLE}' en {DIR_DATOS_RAW}...")
    api.competition_download_files(
        competition=COMPETENCIA_KAGGLE,
        path=str(DIR_DATOS_RAW),
        quiet=False,
    )

    if ruta_zip.exists():
        print(f"Descomprimiendo {ruta_zip.name}...")
        with zipfile.ZipFile(ruta_zip, "r") as zf:
            zf.extractall(DIR_DATOS_RAW)
        ruta_zip.unlink()
        print("Archivo .zip eliminado tras la extracción.")

    print(f"Listo. Datos disponibles en: {DIR_DATOS_RAW}")
    return DIR_DATOS_RAW


if __name__ == "__main__":
    forzar_descarga = "--forzar" in sys.argv
    descargar_datos(forzar=forzar_descarga)
