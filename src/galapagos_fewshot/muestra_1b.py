"""Muestra de entrenamiento espacial y PCA de la etapa 1b."""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .data import coastal_zone
from .split import block_indices, pixel_centers


def cargar_compuesto(cfg, isla, anio, temporada):
    if isla != cfg['islas']['calibracion'] or anio not in cfg['anios']['entrenamiento'] or temporada not in cfg['composicion']['temporadas']:
        raise ValueError('Solo se permiten compuestos de entrenamiento de San Cristóbal')
    ruta = Path('data/interim/1b') / f'{isla}_{anio}_{temporada}.tif'
    with rasterio.open(ruta) as src:
        a = src.read(masked=True).astype(np.float32).filled(np.nan)
        transform = src.transform
        crs = src.crs
    if a.shape[0] != 8:
        raise ValueError(f'{ruta}: se esperaban 8 bandas')
    return a[:6] / 10000, a[6], a[7], transform, crs


def mascara_valida(cfg, calida, garua, obs_c, obs_g, zona):
    mask = zona & np.isfinite(calida).all(axis=0) & np.isfinite(garua).all(axis=0)
    minimo = cfg['composicion']['min_observaciones_por_pixel_temporada_anio']
    mask &= (obs_c >= minimo) & (obs_g >= minimo)
    for bandas in (calida, garua):
        green, swir = bandas[1], bandas[4]
        with np.errstate(divide='ignore', invalid='ignore'):
            mndwi = (green - swir) / (green + swir)
        mask &= np.isfinite(mndwi) & (mndwi <= cfg['agua']['umbral'])
    return mask


def crear_muestra(cfg):
    bloques = pd.read_csv(cfg['particiones']['archivos_congelados']['sc'])
    bloques = bloques[bloques.grupo == 'entrenamiento']
    permitidos = set(zip(bloques.bloque_x, bloques.bloque_y))
    rng = np.random.default_rng(cfg['semilla_base'])
    matrices, metadatos = [], []
    isla = cfg['islas']['calibracion']
    for anio in cfg['anios']['entrenamiento']:
        c, oc, land, transform, crs = cargar_compuesto(cfg, isla, anio, 'calida')
        g, og, land_g, transform_g, crs_g = cargar_compuesto(cfg, isla, anio, 'garua')
        if c.shape != g.shape or transform != transform_g or crs != crs_g:
            raise ValueError(f'Las temporadas de {anio} no están alineadas')
        bx, by = block_indices(land.shape, transform, cfg['particiones']['bloque_m'])
        pares = np.column_stack((bx.ravel(), by.ravel()))
        unicos, inv = np.unique(pares, axis=0, return_inverse=True)
        dentro = np.array([tuple(p) in permitidos for p in unicos])[inv].reshape(land.shape)
        zona = coastal_zone(land == 1, abs(transform.a), cfg['particiones']['zona_costera_m'])
        mask = mascara_valida(cfg, c, g, oc, og, zona & dentro & np.isfinite(land) & np.isfinite(land_g))
        candidatos = np.flatnonzero(mask)
        n = cfg['muestreo']['px_entrenamiento_por_anio']
        if len(candidatos) < n:
            raise ValueError(f'{anio}: solo {len(candidatos)} píxeles válidos, se necesitan {n}')
        idx = rng.choice(candidatos, n, replace=False)
        matrices.append(np.concatenate((c, g)).reshape(cfg['composicion']['variables_por_pixel'], -1)[:, idx].T)
        x, y = pixel_centers(land.shape, transform)
        metadatos.append(pd.DataFrame(dict(anio=anio, x=x.ravel()[idx], y=y.ravel()[idx], bloque_x=bx.ravel()[idx], bloque_y=by.ravel()[idx])))
    X = np.concatenate(matrices)
    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=cfg['teacher']['reduccion']['varianza_acumulada'], svd_solver='full')
    Z = pca.fit_transform(scaler.transform(X))
    if Z.shape[1] != 5:
        raise ValueError(f'PCA produjo {Z.shape[1]} componentes; se esperaban 5 (G6b)')
    return Z, pd.concat(metadatos, ignore_index=True), scaler, pca
