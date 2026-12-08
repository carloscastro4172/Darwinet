"""Diagnóstico DV10: operaciones sobre bloques de entrenamiento autorizados."""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .muestra_1b import cargar_compuesto

ANIOS = (2014, 2015, 2016, 2017, 2018, 2019, 2020, 2022)
RAICES_DATOS = (Path('data/raw').resolve(), Path('data/interim/1b').resolve())
P_COLA = 99.5
MIN_OBS = 5
MIN_REFLECTANCIA, MAX_REFLECTANCIA = -0.05, 1.2


def verificar_referencia(z, regenerada, transformada):
    if not np.array_equal(z, regenerada):
        raise ValueError('La PCA no reproduce Z bit a bit')
    if np.any(np.abs(transformada - z) > 1e-5 * np.max(np.abs(z), axis=0)):
        raise ValueError('La transformación PCA excede la tolerancia por componente')


def guardar_referencia(directorio, scaler, pca, z, variables):
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'variable': variables, 'media': scaler.mean_, 'escala': scaler.scale_}).to_csv(directorio / 'media_escala.csv', index=False)
    pd.DataFrame(pca.components_, index=[f'PC{i + 1}' for i in range(len(pca.components_))], columns=variables).to_csv(directorio / 'componentes.csv', index_label='componente')
    varianza = {'autovalores': pca.explained_variance_.tolist(),
                'varianza_explicada': pca.explained_variance_ratio_.tolist(),
                'varianza_acumulada': np.cumsum(pca.explained_variance_ratio_).tolist(),
                'umbral_colas_pc1': umbral_colas(z[:, 0])}
    (directorio / 'varianza.json').write_text(json.dumps(varianza, indent=2) + '\n')
    archivos = ('media_escala.csv', 'componentes.csv', 'varianza.json')
    (directorio / 'referencia.sha256').write_text(''.join(f'{hashlib.sha256((directorio / nombre).read_bytes()).hexdigest()}  {nombre}\n' for nombre in archivos))


def guardar_ruta(ruta, ajuste=True):
    ruta = Path(ruta).resolve()
    if any(ruta.is_relative_to(raiz) for raiz in RAICES_DATOS):
        match = re.fullmatch(r'san_cristobal_(2014|2015|2016|2017|2018|2019|2020|2021|2022)_(calida|garua)\.tif', ruta.name)
        if not ruta.is_relative_to(RAICES_DATOS[1]) or not match or (ajuste and match.group(1) == '2021'):
            raise ValueError(f'Ruta no autorizada: {ruta}')
    return ruta


def umbral_colas(pc1):
    return float(np.percentile(np.abs(pc1), P_COLA))


def banderas(x, obs_c, obs_g):
    return (np.minimum(obs_c, obs_g) < MIN_OBS, ((x < MIN_REFLECTANCIA) | (x > MAX_REFLECTANCIA)).any(axis=1))


def pliegues(grupos):
    return GroupKFold(n_splits=5).split(np.zeros(len(grupos)), groups=grupos)


def decidir_a1(fraccion, ratio, inferior, superior):
    if fraccion >= .25 and ratio >= 2 and inferior >= 1.5:
        return 'respaldada'
    if ratio <= 1.2 and superior <= 1.5:
        return 'rechazada'
    return 'inconclusa'


def decidir_a2(fraccion, inferior, superior):
    if fraccion >= .5 and inferior >= .45:
        return 'respaldada'
    if fraccion < .25 and superior < .3:
        return 'rechazada'
    return 'inconclusa'


def decidir_b(inferior, superior):
    if inferior >= .25:
        return 'respaldada'
    if superior < .1875:
        return 'rechazada'
    return 'inconclusa'


def decidir_w1(ratio):
    return 'respaldada' if ratio >= 2 else 'rechazada' if ratio <= 1.2 else 'inconclusa'


def bootstrap_bloques(x, grupos, remuestreos=1000, semilla=0):
    _, inv = np.unique(grupos, return_inverse=True)
    n = np.bincount(inv)
    sums = np.bincount(inv, weights=x)
    rng = np.random.default_rng(semilla)
    picks = rng.integers(len(n), size=(remuestreos, len(n)))
    return sums[picks].sum(axis=1) / n[picks].sum(axis=1)


def analizar_colas(colas, flags, grupos, remuestreos=1000, semilla=0):
    colas, flags = np.asarray(colas, bool), np.asarray(flags, bool)
    _, inv = np.unique(grupos, return_inverse=True)
    n = np.bincount(inv)
    nc = np.bincount(inv, weights=colas)
    fc = np.bincount(inv, weights=colas & flags)
    fb = np.bincount(inv, weights=~colas & flags)
    selecciones = np.random.default_rng(semilla).integers(len(n), size=(remuestreos, len(n)))
    def tasas(indices):
        c, f, b, total = (x[indices].sum(axis=-1) for x in (nc, fc, fb, n))
        with np.errstate(divide='ignore', invalid='ignore'):
            cola = f / c
            ratio = cola / (b / (total - c))
        return cola, ratio
    fraccion, ratio = tasas(np.arange(len(n)))
    fracciones, ratios = tasas(selecciones)
    ic_sin = np.quantile(1 - fracciones, [.025, .975])
    ic_ratio = np.quantile(ratios, [.025, .975]) if np.isfinite(ratios).all() else np.array([np.nan, np.nan])
    return {'a1': {'estado': decidir_a1(fraccion, ratio, *ic_ratio) if np.isfinite(ic_ratio).all() else 'inconclusa',
                   'fraccion_cola': float(fraccion), 'ratio': float(ratio) if np.isfinite(ratio) else None,
                   'ic_ratio': ic_ratio.tolist() if np.isfinite(ic_ratio).all() else None},
            'a2': {'estado': decidir_a2(1 - fraccion, *ic_sin), 'fraccion_sin_bandera': float(1 - fraccion), 'ic': ic_sin.tolist()}}


def recuperar_muestra(cfg, meta):
    matrices = []
    for anio in cfg['anios']['entrenamiento']:
        bandas = []
        for temporada in ('calida', 'garua'):
            guardar_ruta(Path('data/interim/1b') / f'san_cristobal_{anio}_{temporada}.tif')
            a, _, _, transform, _ = cargar_compuesto(cfg, 'san_cristobal', anio, temporada)
            filas = meta[meta.anio == anio]
            cols = np.floor((filas.x.to_numpy() - transform.c) / transform.a).astype(int)
            rows = np.floor((filas.y.to_numpy() - transform.f) / transform.e).astype(int)
            bandas.append(a[:, rows, cols].T)
        matrices.append(np.concatenate(bandas, axis=1))
    return np.concatenate(matrices)


def clasificar_anios(z, anios, grupos, remuestreos=1000, semilla=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from threadpoolctl import threadpool_limits

    anios = np.asarray(anios)
    grupos = np.asarray(grupos)
    predicciones = np.empty_like(anios)
    with threadpool_limits(1):
        for train, test in pliegues(grupos):
            modelo = LogisticRegression(max_iter=1000, random_state=semilla)
            modelo.fit(z[train], anios[train])
            predicciones[test] = modelo.predict(z[test])
    clases = np.unique(anios)
    _, bloques = np.unique(grupos, return_inverse=True)
    total = np.zeros((bloques.max() + 1, len(clases)), dtype=int)
    aciertos = np.zeros_like(total)
    for i, clase in enumerate(clases):
        mascara = anios == clase
        total[:, i] = np.bincount(bloques[mascara], minlength=len(total))
        aciertos[:, i] = np.bincount(bloques[mascara], weights=(predicciones[mascara] == clase), minlength=len(total))
    picks = np.random.default_rng(semilla).integers(len(total), size=(remuestreos, len(total)))
    denominador = total[picks].sum(axis=1)
    if np.any(denominador == 0):
        raise ValueError('Un remuestreo no contiene todas las clases')
    valores = (aciertos[picks].sum(axis=1) / denominador).mean(axis=1)
    ic = np.quantile(valores, [.025, .975]).tolist()
    return {'exactitud_equilibrada': float(balanced_accuracy_score(anios, predicciones)),
            'ic': ic, 'estado': decidir_b(*ic), 'clases': clases.tolist(),
            'matriz_confusion': confusion_matrix(anios, predicciones, labels=clases).tolist()}, predicciones


def hipotesis_sensor():
    return {'estado': 'inconclusa', 'razon': 'Los compuestos no contienen sensor por píxel; el año y el sensor están confundidos.'}


def recuperar_observaciones(cfg, meta):
    observaciones = [[], []]
    for anio in cfg['anios']['entrenamiento']:
        filas = meta[meta.anio == anio]
        for i, temporada in enumerate(('calida', 'garua')):
            guardar_ruta(Path('data/interim/1b') / f'san_cristobal_{anio}_{temporada}.tif')
            _, obs, _, transform, _ = cargar_compuesto(cfg, 'san_cristobal', anio, temporada)
            cols = np.floor((filas.x.to_numpy() - transform.c) / transform.a).astype(int)
            rows = np.floor((filas.y.to_numpy() - transform.f) / transform.e).astype(int)
            observaciones[i].append(obs[rows, cols])
    return tuple(np.concatenate(x) for x in observaciones)


def distancias_w1(x, anios, semilla=0):
    from itertools import combinations
    from scipy.stats import wasserstein_distance

    x, anios = np.asarray(x), np.asarray(anios)
    rng = np.random.default_rng(semilla)
    muestras = {a: x[anios == a] for a in np.unique(anios)}
    internos = {}
    for a, valores in muestras.items():
        perm = rng.permutation(len(valores))
        mitad = len(perm) // 2
        if mitad == 0:
            raise ValueError('Cada año necesita al menos dos observaciones')
        internos[a] = np.array([wasserstein_distance(valores[perm[:mitad], j], valores[perm[mitad:], j])
                                for j in range(x.shape[1])])
    filas = []
    for a, b in combinations(muestras, 2):
        for j in range(x.shape[1]):
            entre = wasserstein_distance(muestras[a][:, j], muestras[b][:, j])
            dentro = (internos[a][j] + internos[b][j]) / 2
            filas.append({'anio_a': a, 'anio_b': b, 'variable': j, 'w1_entre': entre,
                          'w1_dentro': dentro, 'ratio': entre / dentro if dentro else np.nan})
    return pd.DataFrame(filas)
