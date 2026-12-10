# Hallazgos — Rama de modelos clásicos (Sebastian)

## Qué se hizo

Pipeline de atributos clásicos sobre escala física común: cada foto se normaliza a 4.6 px/mm usando `ppm_efectivo` de `ppm_updated.csv`, se corta en parches de 256 px (~55×55 mm de suelo) y se extraen 236 atributos por foto (color RGB/HSV/Lab, LBP uniforme, Gabor 4×2, FFT radial). Se promedian los parches y luego las fotos de cada `sample_id`. Se entrenaron Ridge, ElasticNet, RandomForest y ExtraTrees con validación Leave-One-Group-Out (24 folds, sin fuga por muestra) y EMD oficial.

## Resultados (EMD en LOGO, menor es mejor)

| Experimento | Configuración | EMD |
|---|---|---|
| Línea base trivial | Curva promedio | 17.82 |
| Baseline del equipo | 16 atributos físicos + Ridge α=0.1 | 7.60 |
| Modelos propios (236 attrs) | ElasticNet | 8.05 |
| Ablación | Solo Gabor+FFT (64 dims) + Ridge | 7.89 |
| Ablación | Solo color (54 dims) + Ridge | 8.93 |
| Combinado | 16 + 236 attrs + ElasticNet | 7.66 |
| **Ensamble** | **0.7·Ridge(16) + 0.3·ElasticNet(236)** | **7.46** |

## Conclusiones

1. La normalización a escala física (ppm) es indispensable para comparar texturas entre cámaras.
2. El color casi no aporta a granulometría (mejor EMD solo con color: 8.93); la señal está en la textura.
3. Muchos atributos baratos no le ganan a pocos atributos físicamente motivados: 16 bien elegidos (7.60) vs 236 (8.05).
4. El ensamble de curvas sí mejora: promediar predicciones de dos familias de atributos baja la EMD a 7.46, por debajo del baseline.
5. Normalización gray-world (balance de blancos) se probó y empeora todos los modelos (8.38 / 7.60): destruye señal de color real y el dominio cambiante no es cromático.
6. Con 24 muestras, la dimensionalidad manda: concatenar 252 atributos produce overfit (EMD 13.03 con α=0.1); la regularización debe acompañar a la dimensión.
