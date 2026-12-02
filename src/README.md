# Galápagos few-shot: código de la investigación

Pipeline del estudio *Adapting Like Darwin's Finches*: NSGA-II-HDBSCAN descubre etiquetas sin supervisión, un MLP compacto las destila y se compara con KNN y XGBoost en las mismas particiones espaciales. U-Net y Prithvi vienen después y usarán las etiquetas densas y los parches que ya genera este código.

Estado (2026-12-01): el código pasa 36 pruebas sobre datos sintéticos y la verificación de mutaciones atrapa 10 de 10. **Todavía no hay resultados con imágenes reales.**

## 1. Exportar los datos (Google Earth Engine)

`gee/export_islas.js` exporta a Drive (carpeta `galapagos_fewshot`) dos GeoTIFF por isla, en la misma rejilla UTM:

| Archivo | Contenido |
|---|---|
| `<isla>_landsat30.tif` | Landsat 8/9 C2 L2, mediana 2021, 30 m |
| `<isla>_s2_10.tif` | Sentinel-2 L2A ajustado a OLI con coeficientes HLS, 10 m |

Cada archivo trae 11 bandas: 6 de reflectancia, `n_obs`, `land` (SRTM > 0) y las fracciones de referencia de ESA WorldCover v200 (`f_soil`, `f_veg`, `f_water`). WorldCover solo se usa para mapear clusters y evaluar, nunca como entrada.

El script **no se probó en GEE** (este entorno no tiene acceso). Antes de exportar, revisa lo que imprime: el área de tierra de cada rectángulo debe acercarse a la de la isla (San Cristóbal ≈ 558 km², Floreana ≈ 173 km²).

Copia los `.tif` a `Galapagos/data/`.

## 2. Instalar

```bash
conda create -n galapagos python=3.11 -y && conda activate galapagos
pip install -r src/requirements.txt      # instala torch según tu CUDA
python -m pytest -q test                 # debe decir 36 passed
```

## 3. Correr

```bash
# Etapa 1: isla origen (Exp. 1, 2 y 5)
python src/run_stage1.py --scene data/san_cristobal_landsat30.tif --out results/stage1_sc_landsat

# Techo de referencia de la Etapa 2: MLP reentrenado en Sentinel-2
python src/run_stage1.py --scene data/san_cristobal_s2_10.tif --out results/stage1_sc_s2

# Etapa 2: modelos de Landsat aplicados a Sentinel-2 de la misma isla (Exp. 3)
python src/run_transfer.py --source-run results/stage1_sc_landsat \
    --scene data/san_cristobal_s2_10.tif --out results/stage2_sc_s2

# Etapa 3: isla destino, zero-shot y few-shot con 10/20/50/100 por clase (Exp. 4)
python src/run_transfer.py --source-run results/stage1_sc_landsat \
    --scene data/floreana_landsat30.tif --out results/stage3_floreana
python src/run_transfer.py ... --norm target    # variante: normalizar con la propia isla
```

Cada corrida guarda en `metrics.json` (o `transfer.json`) el SHA-256 de la escena y del código. Las cifras que vayan al artículo deben copiarse de esos archivos.

## 4. Qué hace cada pieza

| Módulo | Función |
|---|---|
| `data.py` | Lee el GeoTIFF, máscaras, franja costera (300 m), referencia "pura" (≥ 90 % de una clase) |
| `split.py` | Bloques de 1920 m anclados al origen del CRS: 60/20/20 train/val/test, iguales para Landsat y S2 |
| `discovery.py` | NSGA-II (pymoo) sobre `min_cluster_size`, `min_samples`, `epsilon` y método; objetivos DBCV y ruido; punto de rodilla |
| `mapping.py` | Cluster → macro-clase por mayoría en bloques de entrenamiento; soft-labels; auditoría DVI/MSI |
| `mlp.py` | MLP Input→64→LayerNorm→32→3 (2 755 parámetros), destilación con entropía cruzada suave |
| `fewshot.py` | Congelar capas (`input`, `head`, `full`) + L2-SP |
| `baselines.py` | KNN escalado, XGBoost |
| `patches.py` | Etiquetas densas del maestro y parches para U-Net/Prithvi |
| `hls.py` | Coeficientes HLS MSI→OLI (los mismos del script GEE; `test_hls.py` lo comprueba) |

## 5. Decisiones a confirmar antes de las corridas reales

1. **Selección en el frente de Pareto.** En una prueba sintética, el punto de rodilla con `--min-clusters 3` eligió una solución que no cubría la clase suelo/roca, y todos los modelos cayeron con ella. El script avisa cuando pasa. Conviene fijar la regla antes de ver resultados: subir `--min-clusters` o exigir que los clusters cubran las 3 clases.
2. **NIR de Sentinel-2 = B8A (20 m), no B8.** HLS empareja OLI B5 con MSI 8A. NIR y SWIR de S2 quedan a 20 m efectivos.
3. **Sin normalización BRDF.** HLS la aplica antes del ajuste espectral; aquí no.
4. **Referencia = ESA WorldCover 2021**, no verdad de campo. Para el artículo conviene añadir puntos fotointerpretados.
5. **DVI y MSI** se calculan con las mismas bandas de entrada: indican plausibilidad física, no evidencia independiente.
6. **Agua.** El mar de la franja costera es fácil de separar e infla el F1 macro, así que también se reporta `f1_macro_land` (solo suelo y vegetación).

## 6. Pruebas

`test/` usa islas sintéticas de `make_synthetic.py`, solo para comprobar el software. Incluye controles que deben fallar: referencia revuelta, referencia invertida solo en bloques de test y coeficientes HLS alterados. `test/mutation_check.py` introduce 10 errores en el código y confirma que cada uno rompe al menos una prueba.
