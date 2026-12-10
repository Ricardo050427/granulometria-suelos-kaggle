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


class Rotar90:
    """Gira 0, 90, 180 o 270 grados. Con ángulos cualquiera quedaban esquinas negras en el parche
    que en las fotos reales no existen."""

    def __call__(self, img: Image.Image) -> Image.Image:
        k = np.random.randint(4)
        giros = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]
        return img if k == 0 else img.transpose(giros[k])


class AchicarYAgrandar:
    """Achica el parche y lo vuelve a su tamaño: pierde detalle fino como pasa al reescalar fotos."""

    def __init__(self, factor_min: float = 0.5, factor_max: float = 0.9):
        self.factor_min, self.factor_max = factor_min, factor_max

    def __call__(self, img: Image.Image) -> Image.Image:
        f = np.random.uniform(self.factor_min, self.factor_max)
        chico = img.resize((max(8, round(img.width * f)), max(8, round(img.height * f))), Image.Resampling.BILINEAR)
        return chico.resize(img.size, Image.Resampling.BILINEAR)


class CompresionJPEG:
    """Guarda el parche en JPEG con una calidad al azar (cada cámara/app comprime distinto)."""

    def __init__(self, calidad_min: int = 50, calidad_max: int = 95):
        self.calidad_min, self.calidad_max = calidad_min, calidad_max

    def __call__(self, img: Image.Image) -> Image.Image:
        import io

        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(np.random.randint(self.calidad_min, self.calidad_max + 1)))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def transformaciones_entrenamiento(tam: int = TAM_PARCHE, degradar: bool = True) -> T.Compose:
    """Augmentation pensado para el cambio de cámara (Android -> iPhone).

    - Escala +-15%: el ppm de cada cámara no es exacto, así la red no se casa con un tamaño.
    - Giros y volteos: el suelo no tiene "arriba", cualquier orientación vale.
    - Degradar (achicar/agrandar, JPEG, blur): con redes congeladas vi que las fotos de iPhone
      se ven distintas para la red pero no por color ni nitidez, y corregir las fotos de prueba
      a mano salió peor (experimentos.csv). Mejor que la red aprenda a no fijarse en eso.
    - ColorJitter fuerte: los iPhone tienen otro balance de blancos y brillo (ver EDA sección 5).
    """
    pasos = [
        T.RandomResizedCrop(tam, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        Rotar90(),
    ]
    if degradar:
        pasos += [
            T.RandomApply([AchicarYAgrandar()], p=0.4),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.2))], p=0.3),
            T.RandomApply([CompresionJPEG()], p=0.5),
        ]
    pasos += [
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.RandomGrayscale(p=0.1),
        T.ToTensor(),
        T.Normalize(MEDIA_IMAGENET, STD_IMAGENET),
    ]
    return T.Compose(pasos)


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


# ---------------------------------------------------------------------------
# Cabeza monótona y pérdida EMD
# ---------------------------------------------------------------------------

class CabezaCurva(torch.nn.Module):
    """Convierte un vector de atributos en una curva acumulada válida.

    En vez de predecir los 11 valores directo, predigo cuánto suelo cae en cada
    "escalón" (softmax, suman 1) y hago la suma acumulada. Así la curva siempre
    es creciente, está en [0, 1] y el último tamiz (200 mm) da exactamente 1,
    sin tener que corregirla después.
    """

    def __init__(self, dim_entrada: int, n_tamices: int = len(COLUMNAS_TAMICES), dropout: float = 0.3):
        super().__init__()
        self.capa = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(dim_entrada, n_tamices))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(torch.softmax(self.capa(x), dim=-1), dim=-1)


class PerdidaEMD(torch.nn.Module):
    """La misma EMD de src/metricas.py pero en torch, para poder entrenar con ella.

    Área trapezoidal de |F_real - F_pred| sobre log10(mm), dividida entre el rango.
    Las curvas entran en fracción [0, 1]; multiplico por 100 para que el número
    salga en la misma escala que la métrica oficial.
    """

    def __init__(self):
        super().__init__()
        from src.metricas import LOG_TAMICES, RANGO_LOG

        dx = np.diff(LOG_TAMICES) / RANGO_LOG
        # pesos del trapecio: cada punto pesa la mitad de sus intervalos vecinos
        w = np.zeros(len(LOG_TAMICES))
        w[:-1] += dx / 2
        w[1:] += dx / 2
        self.register_buffer("pesos", torch.tensor(w, dtype=torch.float32))

    def forward(self, pred: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        return 100.0 * ((pred - real).abs() * self.pesos).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Opción 1: red congelada como extractor de atributos + Ridge
# ---------------------------------------------------------------------------
# Con solo 24 muestras, entrenar toda la red es fácil que se sobreajuste.
# Lo primero que pruebo es dejar la red fija, sacar un vector por foto y
# ponerle encima un modelo lineal regularizado.

def elegir_dispositivo() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tipo_precision_mixta() -> torch.dtype:
    """bfloat16 si la GPU lo soporta (Ampere en adelante: mi 3050 Ti, L4, A100).
    Las T4 de Colab no lo soportan, ahí uso float16 (con GradScaler al entrenar).

    Ojo: no uso torch.cuda.is_bf16_supported() porque en versiones nuevas dice que sí en la
    T4 (cuenta la emulación) y luego la convolución truena con "unable to find an engine".
    Reviso la generación de la GPU: bfloat16 de verdad es desde capacidad 8.0 (Ampere).
    """
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def crear_extractor(nombre: str = "convnext_tiny.fb_in22k", dispositivo: torch.device | None = None, **kwargs_timm):
    """Carga una red preentrenada de timm sin su capa de clasificación (num_classes=0).

    kwargs_timm pasa opciones extra a timm; por ejemplo DINOv2 viene para 518 px y
    con dynamic_img_size=True acepta mis parches de 224.
    """
    import timm

    dispositivo = dispositivo or elegir_dispositivo()
    if "dinov2" in nombre:
        kwargs_timm.setdefault("dynamic_img_size", True)
    red = timm.create_model(nombre, pretrained=True, num_classes=0, **kwargs_timm)
    return red.eval().to(dispositivo)


@torch.no_grad()
def extraer_embeddings(
    catalogo: pd.DataFrame,
    extractor: torch.nn.Module,
    max_parches: int = 16,
    tta: bool = True,
    tam_lote: int = 32,
) -> np.ndarray:
    """Un vector por foto: promedio de los embeddings de sus parches.

    Con tta=True también paso cada parche volteado y lo promedio (ayuda un poco
    a que el vector no dependa de la orientación de la foto).
    """
    dispositivo = next(extractor.parameters()).device
    tf = transformaciones_evaluacion()
    salida = []
    for r in catalogo.itertuples():
        img = cargar_foto_escala_fisica(r.ruta, r.ppm_efectivo)
        x = torch.stack([tf(p) for p in rejilla_parches(img, max_parches=max_parches)])
        vecs = []
        for i in range(0, len(x), tam_lote):
            lote = x[i:i + tam_lote].to(dispositivo)
            v = extractor(lote)
            if tta:
                v = (v + extractor(lote.flip(-1)) + extractor(lote.flip(-2))) / 3
            vecs.append(v.float().cpu())
        salida.append(torch.cat(vecs).mean(0).numpy())
    return np.stack(salida)


def evaluar_ridge_congelado(
    embeddings: np.ndarray,
    catalogo: pd.DataFrame,
    etiquetas: pd.DataFrame,
    alphas: tuple[float, ...] = (1, 10, 100, 1000),
) -> pd.DataFrame:
    """Ridge sobre los embeddings, validado con LOGO por muestra (src/validacion.py).

    Regresa la EMD de validación para cada alpha. Las predicciones de las fotos
    de una muestra se promedian antes de medir, igual que en la evaluación oficial.
    """
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.validacion import agregar_y_evaluar_por_muestra, iterar_logo_fotos

    cat = catalogo.reset_index(drop=True)
    Y = etiquetas.set_index("sample_id").loc[cat["sample_id"], COLUMNAS_TAMICES].to_numpy(dtype=float)

    resultados = []
    for alpha in alphas:
        preds = np.zeros_like(Y)
        for _, idx_tr, idx_va in iterar_logo_fotos(cat):
            modelo = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            modelo.fit(embeddings[idx_tr], Y[idx_tr])
            preds[idx_va] = modelo.predict(embeddings[idx_va])
        emd, _ = agregar_y_evaluar_por_muestra(cat["sample_id"], preds, etiquetas)
        resultados.append({"alpha": alpha, "emd_logo": emd})
    return pd.DataFrame(resultados)


# ---------------------------------------------------------------------------
# Opción 2: fine-tuning de la red completa con pérdida EMD
# ---------------------------------------------------------------------------

class ModeloCurva(torch.nn.Module):
    """Red preentrenada (timm) + CabezaCurva. Sale la curva en fracción [0, 1]."""

    def __init__(self, nombre: str = "convnext_tiny.fb_in22k", dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        import timm

        self.red = timm.create_model(nombre, pretrained=pretrained, num_classes=0)
        self.cabeza = CabezaCurva(self.red.num_features, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cabeza(self.red(x))


def entrenar_modelo(
    catalogo: pd.DataFrame,
    etiquetas: pd.DataFrame,
    nombre: str = "convnext_tiny.fb_in22k",
    epocas: int = 15,
    parches_por_foto: int = 8,
    tam_lote: int = 16,
    lr_red: float = 2e-5,
    lr_cabeza: float = 1e-3,
    peso_decay: float = 0.05,
    degradar: bool = True,
    semilla: int = 42,
    verbose: bool = True,
) -> ModeloCurva:
    """Entrena un modelo con las fotos del catálogo que le paso (ya filtradas por fold).

    La red usa un learning rate mucho más chico que la cabeza para no "olvidar"
    lo que aprendió en ImageNet (con 24 muestras es muy fácil arruinarla).
    Con degradar=False se entrena sin el augmentation de achicar/JPEG/blur (para comparar).
    """
    from torch.utils.data import DataLoader

    from src.config import fijar_semillas

    fijar_semillas(semilla)
    torch.manual_seed(semilla)
    dispositivo = elegir_dispositivo()

    ds = ParchesSuelo(
        catalogo, etiquetas, parches_por_foto=parches_por_foto,
        transform=transformaciones_entrenamiento(degradar=degradar),
    )
    dl = DataLoader(ds, batch_size=tam_lote, shuffle=True, drop_last=len(ds) > tam_lote)

    modelo = ModeloCurva(nombre).to(dispositivo)
    opt = torch.optim.AdamW(
        [
            {"params": modelo.red.parameters(), "lr": lr_red},
            {"params": modelo.cabeza.parameters(), "lr": lr_cabeza},
        ],
        weight_decay=peso_decay,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr_red, lr_cabeza], total_steps=epocas * len(dl), pct_start=0.1
    )
    perdida = PerdidaEMD().to(dispositivo)
    usar_amp = dispositivo.type == "cuda"
    tipo_amp = tipo_precision_mixta()
    # con float16 los gradientes chicos se vuelven cero; el GradScaler lo evita
    escalador = torch.amp.GradScaler("cuda", enabled=usar_amp and tipo_amp == torch.float16)

    for ep in range(epocas):
        modelo.train()
        total = 0.0
        for x, y, _ in dl:
            x, y = x.to(dispositivo), y.to(dispositivo)
            with torch.autocast(dispositivo.type, dtype=tipo_amp, enabled=usar_amp):
                pred = modelo(x)
            loss = perdida(pred.float(), y)
            opt.zero_grad()
            escalador.scale(loss).backward()
            escalador.step(opt)
            escalador.update()
            sched.step()
            total += loss.item() * len(x)
        if verbose:
            print(f"  época {ep + 1}/{epocas}  EMD train (parches) = {total / len(ds):.3f}")
    return modelo.eval()


@torch.no_grad()
def predecir_fotos(modelo: ModeloCurva, catalogo: pd.DataFrame, max_parches: int = 16, tta: bool = True) -> np.ndarray:
    """Curva predicha por foto en escala 0-100 (promedio de la rejilla de parches)."""
    dispositivo = next(modelo.parameters()).device
    tf = transformaciones_evaluacion()
    salida = []
    for r in catalogo.itertuples():
        img = cargar_foto_escala_fisica(r.ruta, r.ppm_efectivo)
        x = torch.stack([tf(p) for p in rejilla_parches(img, max_parches=max_parches)]).to(dispositivo)
        with torch.autocast(dispositivo.type, dtype=tipo_precision_mixta(), enabled=dispositivo.type == "cuda"):
            p = modelo(x).float()
            if tta:
                p = (p + modelo(x.flip(-1)).float() + modelo(x.flip(-2)).float()) / 3
        salida.append(100.0 * p.mean(0).cpu().numpy())
    return np.stack(salida)


def validar_finetuning(
    catalogo: pd.DataFrame,
    etiquetas: pd.DataFrame,
    n_splits: int = 6,
    **kwargs_entrenar,
) -> tuple[float, np.ndarray]:
    """Validación cruzada por grupos (iterar_folds_fotos de Ricardo) para el fine-tuning.

    Uso 6 folds y no LOGO porque entrenar 24 redes tarda demasiado.
    Regresa la EMD fuera de fold y las predicciones por foto (sirven luego para el ensamble).
    """
    from src.validacion import agregar_y_evaluar_por_muestra, iterar_folds_fotos

    cat = catalogo.reset_index(drop=True)
    preds = np.zeros((len(cat), len(COLUMNAS_TAMICES)))
    for fold, idx_tr, idx_va in iterar_folds_fotos(cat, etiquetas, n_splits=n_splits):
        print(f"fold {fold}: {len(idx_tr)} fotos train, {len(idx_va)} fotos val")
        modelo = entrenar_modelo(cat.iloc[idx_tr], etiquetas, **kwargs_entrenar)
        preds[idx_va] = predecir_fotos(modelo, cat.iloc[idx_va])
        del modelo
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    emd, _ = agregar_y_evaluar_por_muestra(cat["sample_id"], preds, etiquetas)
    print(f"EMD validación ({n_splits} folds): {emd:.3f}")
    return emd, preds
