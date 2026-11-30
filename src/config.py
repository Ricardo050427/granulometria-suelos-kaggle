"""Configuración centralizada del proyecto (rutas y reproducibilidad)."""

from pathlib import Path
import random
import numpy as np

# Raíz del repositorio (dos niveles arriba de este archivo: src/config.py -> raíz)
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

# Carpetas principales
DIR_DATOS = RAIZ_PROYECTO / "datos"
DIR_DATOS_RAW = DIR_DATOS / "raw"
DIR_DATOS_PROCESADOS = DIR_DATOS / "procesados"
DIR_LEADERBOARD = RAIZ_PROYECTO / "leaderboard"

# Identificador oficial de la competencia en Kaggle
COMPETENCIA_KAGGLE = "soil-grain-size-from-photos"

# Semilla fija para garantizar reproducibilidad en todos los experimentos
SEMILLA = 42


def fijar_semillas(semilla: int = SEMILLA) -> None:
    """Fija las semillas aleatorias de Python y NumPy para reproducibilidad."""
    random.seed(semilla)
    np.random.seed(semilla)
