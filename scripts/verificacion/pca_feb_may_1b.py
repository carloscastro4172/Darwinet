"""Medición G6b (etapa 1b, registro §4.1): PCA de las 12 variables (6 bandas × 2 temporadas) en píxeles
de entrenamiento de San Cristóbal, con la ventana registrada (cálida feb–may, garúa jun–dic).

Sustituye a G6, que se midió con ene–may. Lee los compuestos locales de data/interim/1b (solo lectura).
Filas: píxel × año con ≥ 3 observaciones en ambas temporadas, dentro de tierra más franja marina de
300 m (zona de la etapa 1), en bloques de entrenamiento y sin agua por MNDWI > 0 en ninguna temporada.
Escribe results/stage1b_mediciones/G6b_pca_feb_may.json.
"""
import csv
import json

import numpy as np
import rasterio
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from darwinet.aoi import ROOT
from galapagos_fewshot.data import coastal_zone
from galapagos_fewshot.split import block_indices
from galapagos_fewshot.stage1b_config import anios_entrenamiento, cargar

TEMPORADAS = ('calida', 'garua')
MUESTRA_POR_ANIO = 30000
SEMILLA = 0
RESOLUCION_M = 30
ZONA_COSTERA_M = 300
BLOQUE_M = 1920
SALIDA = ROOT / 'results/stage1b_mediciones/G6b_pca_feb_may.json'
# Orden de bandas de los compuestos: blue, green, red, nir, swir1, swir2, n_obs, land
BLUE, GREEN, RED, NIR, SWIR1, SWIR2, NOBS, LAND = range(8)


def grupos_bloques():
    with open(ROOT / 'results/stage1b_registro/particiones_sc.csv', encoding='utf-8') as archivo:
        return {(int(f['bloque_x']), int(f['bloque_y'])): f['grupo'] for f in csv.DictReader(archivo)}


def leer(anio, temporada):
    with rasterio.open(ROOT / f'data/interim/1b/san_cristobal_{anio}_{temporada}.tif') as src:
        return src.read().astype(float), src.transform, src.shape


def medir_anio(anio, grupos):
    compuestos = {t: leer(anio, t) for t in TEMPORADAS}
    _, transform, shape = compuestos['calida']
    tierra = compuestos['calida'][0][LAND] == 1
    zona = coastal_zone(tierra, RESOLUCION_M, ZONA_COSTERA_M)
    bx, by = block_indices(shape, transform, BLOQUE_M)
    entrenamiento = np.zeros(shape, bool)
    for (x, y), grupo in grupos.items():
        if grupo == 'entrenamiento':
            entrenamiento |= (bx == x) & (by == y)
    base = zona & entrenamiento
    con_obs = np.ones(shape, bool)
    agua = np.zeros(shape, bool)
    bandas = []
    for temporada in TEMPORADAS:
        datos = compuestos[temporada][0]
        reflectancia = datos[:6] / 10000
        with np.errstate(divide='ignore', invalid='ignore'):
            mndwi = (reflectancia[GREEN] - reflectancia[SWIR1]) / (reflectancia[GREEN] + reflectancia[SWIR1])
        agua |= mndwi > 0
        con_obs &= datos[NOBS] >= 3
        bandas.append(reflectancia)
    filas = base & con_obs & ~agua
    fraccion_faltante = float((base & ~con_obs).sum() / base.sum()) if base.sum() else None
    fraccion_agua = float((base & con_obs & agua).sum() / base.sum()) if base.sum() else None
    X = np.concatenate([b[:, filas].T for b in bandas], axis=1)
    rng = np.random.default_rng(SEMILLA)
    if len(X) > MUESTRA_POR_ANIO:
        X = X[rng.choice(len(X), MUESTRA_POR_ANIO, replace=False)]
    return X, fraccion_faltante, fraccion_agua


def main():
    cfg = cargar(ROOT / 'configs/stage1b.yaml')
    anios = anios_entrenamiento(cfg)
    grupos = grupos_bloques()
    muestras, faltante, agua, filas = [], {}, {}, {}
    for anio in anios:
        X, faltante[anio], agua[anio] = medir_anio(anio, grupos)
        filas[anio] = len(X)
        muestras.append(X)
        print(f'{anio}: filas {len(X)}, faltante {faltante[anio]:.4f}, agua {agua[anio]:.4f}', flush=True)
    X = np.concatenate(muestras)
    Z = StandardScaler().fit_transform(X)
    acumulada = np.cumsum(PCA().fit(Z).explained_variance_ratio_)
    resultado = {
        'ventana': {'calida': '02-01 a 05-31', 'garua': '06-01 a 12-31'},
        'anios_entrenamiento': anios,
        'filas_por_anio': filas,
        'filas_total': int(len(X)),
        'fraccion_faltante_por_anio': faltante,
        'fraccion_agua_por_anio': agua,
        'varianza_acumulada': [round(float(v), 4) for v in acumulada],
        'componentes_para_95pct': int(np.searchsorted(acumulada, 0.95) + 1),
        'nota': 'Sustituye a G6 (ene–may). Filas: píxel × año con ≥3 obs en ambas temporadas, zona de la etapa 1, bloques de entrenamiento, sin agua por MNDWI > 0. Muestra de hasta 30.000 filas por año.',
    }
    SALIDA.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: resultado[k] for k in ('filas_total', 'componentes_para_95pct')}), flush=True)


if __name__ == '__main__':
    main()
