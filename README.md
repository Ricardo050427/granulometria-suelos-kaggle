# Predicción de Curvas Granulométricas de Suelos a partir de Imágenes (Kaggle)

Proyecto integrador — **Reconocimiento de Patrones (UNISON)**  
Competencia: [Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos)  
Equipo: **Fransisco Ricardo Hernandez Astorga · Sebastian Alcantar Vicencio · Kevin Osmar Nunez Manriquez**

---

## 1. Problema
Predecir la **curva granulométrica acumulada** (porcentaje en peso que pasa por 11 tamices, desde `0.002 mm` hasta `200 mm`) a partir de fotografías superficiales de suelo tomadas con celular.  
La métrica oficial es la **Distancia de Wasserstein 1D (EMD)** entre la curva real y la curva predicha .

## 2. Datos
- **Entrenamiento:** 24 muestras de suelo (`sample_id`), 127 fotografías tomadas con 3 celulares Android (`Motorola Edge`, `Samsung A52`, `Motorola Edge 60 Fusion`).
- **Prueba:** 10 muestras de suelo, 35 fotografías tomadas con cámaras no vistas en entrenamiento (`iPhone 14` e `iPhone 16`).
- **Escala física (`ppm_updated.csv`):** cada celular tiene una resolución física distinta (`4.55` a `19.53 px/mm` efectivos), por lo que es indispensable normalizar todas las imágenes a una escala común en **mm/píxel**.

## 3. Validación
Para evitar fuga de información entre fotos de una misma muestra y medir la resistencia al cambio de celular, usamos dos esquemas en [src/validacion.py](src/validacion.py):
- **LOGO (*Leave-One-Group-Out*):** 24 folds, dejando fuera una muestra completa (`sample_id`) en cada iteración.
- **LOCO (*Leave-One-Camera-Out*):** 3 folds, dejando fuera todas las fotos de un celular completo para simular el salto de dominio Android → iPhone.

Toda predicción pasa por `proyectar_curva_valida` en [src/metricas.py](src/metricas.py) para garantizar valores en `[0, 100]`, monotonicidad no decreciente y `F(200 mm) = 100`.

## 4. Línea base, rama clásica y fallos
- **Línea base trivial (`exp_01`):** curva promedio de entrenamiento → LOGO `17.82`, Kaggle Private **`83.61`** (`#901 / 1071`, top 84.1%).
- **16 atributos físicos (`exp_02` y `exp_03`, [src/linea_base.py](src/linea_base.py)):** 8 bandas radiales FFT + 4 Laplacianos + 4 rugosidades locales en recorte central de `60×60 mm`.
  - Con `Ridge(alpha=0.1)` sobreajustó las cámaras Android (LOGO `7.60`, pero Kaggle Private **`86.35`**).
  - Con `Ridge(alpha=50)` resistió mejor el cambio de cámara (LOGO `8.43`, Kaggle Private **`75.68`**, `#807 / 1071`).
- **Rama clásica por parches (`exp_04`–`exp_18`, [src/atributos.py](src/atributos.py), [src/modelos_clasicos.py](src/modelos_clasicos.py)):**
  - 236 atributos (color RGB/HSV/Lab, LBP, Gabor y FFT) normalizados a `4.6 px/mm`.
  - **Hallazgos y fallos documentados:**
    - El color casi no aporta señal (`solo_color` LOGO `8.93`) y la normalización *gray-world* (`balance_gris`) empeoró los resultados (`8.38` vs `8.05`).
    - La textura pura (`Gabor+FFT`, 64 dims) con `Ridge(alpha=10)` fue lo más estable entre cámaras (`LOGO = 7.89`, `LOCO = 7.93`).
    - Con 24 muestras, concatenar 252 atributos con poca regularización (`alpha=0.1`) produce *overfit* severo (`LOGO = 13.03`).

## 5. Modelo final
El mejor resultado se obtuvo en [libretas/04-envio-final.ipynb](libretas/04-envio-final.ipynb) combinando **normalización física estricta + escala de grises + Transfer Learning congelado con DINOv2**:
1. **Resolución física común (`4.55 px/mm`) y escala de grises:** todas las fotos se reducen a la misma resolución efectiva y se pasan a grises para eliminar el *domain shift* cromático y de nitidez entre Android y iPhone.
2. **Recortes multiescala:** ventanas físicas de `150 mm` (grava/piedras), `90 mm` (meso) y `40 mm` (arena fina) con volteo horizontal.
3. **Extractores congelados (`timm`):** `dinov2_b14` y `dinov2_b14_reg4` (DINOv2-Base con y sin *registers*).
4. **Cabeza `Ridge(alpha=300)`** balanceada por muestra (`sample_weight = 1 / n_fotos_muestra`) y **ensamble 50/50** de ambos modelos.

## 6. Resultados y posición en Kaggle
| Experimento / Envío | Private Score | Public Score | Lugar equivalente |
|---|---:|---:|---:|
| `exp_01` MediaTrivial | `83.60635` | `102.37237` | `#901 / 1071` (top 84.1%) |
| `exp_03` Ridge α=50 (16 attrs) | `75.68102` | `62.17831` | `#807 / 1071` (top 75.4%) |
| `submission_dl_dinov2_b14_gris_Ridge_a1000` | `55.43590` | `62.70448` | `#539 / 1071` (top 50.3%) |
| `submission_iter3_blend_2dinov2` | `54.10377` | `62.56568` | Top 50% |
| **`submission_iter5_norm_blend` (Final)** | **`49.57215`** | **`62.95580`** | **`#479 / 1071` (top 44.7%)** |

![Envío final en Kaggle](leaderboard/envio_final.png)

![Posición equivalente en el Private Leaderboard](leaderboard/posicion_privada.png)

## 7. Cómo reproducirlo
```bash
# 1. Instalar dependencias (incluyendo PyTorch y timm para DINOv2)
uv sync --extra dl

# 2. Descargar datos de Kaggle en datos/raw/
uv run python datos/descargar.py

# 3. Ejecutar la libreta final para generar datos/procesados/submission_final.csv
uv run jupyter nbconvert --to notebook --execute libretas/04-envio-final.ipynb
```
