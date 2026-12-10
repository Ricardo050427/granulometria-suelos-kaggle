"""Parte 3 - Deep Learning (Kevin).

Aquí va todo lo de redes preentrenadas: cómo saco los parches de las fotos,
la pérdida EMD, el extractor congelado y el fine-tuning.

Idea principal: en entrenamiento las fotos están a ~4.57 px/mm y en prueba (iPhone)
a ~14-20 px/mm. Si le paso a la red un recorte de 224 px tal cual, en prueba vería
un "zoom" de 3 a 4 veces y los granos se verían más grandes de lo que son.
Por eso primero reescalo cada foto a la misma resolución física (PPM_OBJETIVO)
usando el ppm_efectivo que calcula src/datos.py, y luego recorto parches.
"""

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from src.datos import COLUMNAS_TAMICES

# Resolución física común para todas las fotos. Uso 4.5 px/mm porque casi todo
# entrenamiento ya está en ~4.57, así no tengo que inventar detalle subiendo resolución.
PPM_OBJETIVO = 4.5
# 224 px a 4.5 px/mm son ~50 mm de suelo por parche
TAM_PARCHE = 224

# Media y desviación de ImageNet (las redes de timm/torchvision se entrenaron con esto)
MEDIA_IMAGENET = (0.485, 0.456, 0.406)
STD_IMAGENET = (0.229, 0.224, 0.225)


def cargar_foto_escala_fisica(ruta: str, ppm_efectivo: float, ppm_objetivo: float = PPM_OBJETIVO) -> Image.Image:
    """Abre la foto y la reescala para que quede en ppm_objetivo píxeles por mm."""
    img = Image.open(ruta).convert("RGB")
    factor = ppm_objetivo / ppm_efectivo
    if abs(factor - 1.0) > 0.01:
        nuevo = (max(1, round(img.width * factor)), max(1, round(img.height * factor)))
        img = img.resize(nuevo, Image.Resampling.LANCZOS)
    return img


def transformaciones_entrenamiento(tam: int = TAM_PARCHE) -> T.Compose:
    """Augmentation pensado para el cambio de cámara (Android -> iPhone).

    - Escala +-15%: el ppm de cada cámara no es exacto, así la red no se casa con un tamaño.
    - Giros y volteos: el suelo no tiene "arriba", cualquier orientación vale.
    - ColorJitter fuerte: los iPhone tienen otro balance de blancos y brillo (ver EDA sección 5).
    """
    return T.Compose([
        T.RandomResizedCrop(tam, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation(90)], p=0.5),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(MEDIA_IMAGENET, STD_IMAGENET),
    ])


def transformaciones_evaluacion() -> T.Compose:
    return T.Compose([T.ToTensor(), T.Normalize(MEDIA_IMAGENET, STD_IMAGENET)])


def rejilla_parches(img: Image.Image, tam: int = TAM_PARCHE, max_parches: int = 16) -> list[Image.Image]:
    """Corta la foto en una rejilla de parches sin augmentation (para evaluar/predecir).

    Si caben más de max_parches me quedo con unos repartidos por toda la foto.
    """
    if img.width < tam or img.height < tam:
        # foto muy chica: la agrando lo mínimo para sacar al menos un parche
        f = tam / min(img.width, img.height)
        img = img.resize((round(img.width * f) + 1, round(img.height * f) + 1), Image.Resampling.LANCZOS)

    xs = np.linspace(0, img.width - tam, max(1, img.width // tam)).astype(int)
    ys = np.linspace(0, img.height - tam, max(1, img.height // tam)).astype(int)
    cajas = [(x, y) for y in ys for x in xs]
    if len(cajas) > max_parches:
        idx = np.linspace(0, len(cajas) - 1, max_parches).astype(int)
        cajas = [cajas[i] for i in idx]
    return [img.crop((x, y, x + tam, y + tam)) for x, y in cajas]


class ParchesSuelo(Dataset):
    """Dataset de parches aleatorios para entrenar.

    Cada foto se carga una sola vez ya reescalada (son pocas, caben en memoria) y en cada
    época se sacan `parches_por_foto` recortes al azar de cada una. La etiqueta de un
    parche es la curva de su muestra, en fracción [0, 1].
    """

    def __init__(
        self,
        catalogo: pd.DataFrame,
        etiquetas: pd.DataFrame | None = None,
        parches_por_foto: int = 8,
        transform: T.Compose | None = None,
        tam: int = TAM_PARCHE,
    ):
        self.catalogo = catalogo.reset_index(drop=True)
        self.parches_por_foto = parches_por_foto
        self.transform = transform or transformaciones_entrenamiento(tam)
        # el recorte "grande" que luego RandomResizedCrop achica; así queda margen para escalar
        self.tam_recorte = int(tam * 1.15)

        self.fotos = [
            cargar_foto_escala_fisica(r.ruta, r.ppm_efectivo) for r in self.catalogo.itertuples()
        ]

        if etiquetas is not None:
            mapa = etiquetas.set_index("sample_id")[COLUMNAS_TAMICES]
            curvas = mapa.loc[self.catalogo["sample_id"]].to_numpy(dtype=np.float32) / 100.0
            self.curvas = torch.from_numpy(curvas)
        else:
            self.curvas = None

    def __len__(self) -> int:
        return len(self.fotos) * self.parches_por_foto

    def __getitem__(self, i: int):
        i_foto = i // self.parches_por_foto
        img = self.fotos[i_foto]
        t = min(self.tam_recorte, img.width, img.height)
        x = np.random.randint(0, img.width - t + 1)
        y = np.random.randint(0, img.height - t + 1)
        parche = self.transform(img.crop((x, y, x + t, y + t)))
        if self.curvas is None:
            return parche, i_foto
        return parche, self.curvas[i_foto], i_foto
