"""Diagnóstico exploratorio DV8; no modifica el teacher registrado."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
import rasterio.transform

from .discovery import fit_hdbscan
from .muestra_1b import cargar_compuesto, crear_muestra
from .split import stratified_by_block
from .stage1b_config import cargar
from .teacher_1b import canonico, dbcv_canonica, filtrar_estabilidad, parametros


def submuestra(n, rng):
    return rng.choice(n, int(n * 0.63), replace=False)


def umbral_observaciones(obs, minimo_filas=1000):
    if len(obs) < minimo_filas:
        raise ValueError('Muestra insuficiente')
    umbral = min(8, int(np.sort(obs)[-minimo_filas]))
    return obs >= umbral, umbral


def contar_supervivientes(scores):
    return [sum(v >= umbral for v in scores.values()) for umbral in (0.4, 0.5, 0.6)]


def reconstruir(cfg, meta):
    variables = np.empty((len(meta), 12), dtype=np.float32)
    obs = np.empty(len(meta), dtype=np.float32)
    for anio in cfg['anios']['entrenamiento']:
        indices = np.flatnonzero(meta.anio.to_numpy() == anio)
        observaciones = []
        for j, temporada in enumerate(('calida', 'garua')):
            bandas, n_obs, _, transform, _ = cargar_compuesto(cfg, cfg['islas']['calibracion'], anio, temporada)
            filas, cols = rasterio.transform.rowcol(transform, meta.x.iloc[indices], meta.y.iloc[indices])
            variables[indices, j * 6:(j + 1) * 6] = bandas[:, filas, cols].T
            observaciones.append(n_obs[filas, cols])
        obs[indices] = np.minimum(*observaciones)
    return variables, obs


def estabilidad(X, p, seed, remuestreos, reemplazo):
    modelo = fit_hdbscan(X, p, prediction_data=True)
    rng = np.random.default_rng(seed)
    replicas = []
    for _ in range(remuestreos):
        idx = rng.integers(0, len(X), len(X)) if reemplazo else submuestra(len(X), rng)
        replica = fit_hdbscan(canonico(X[idx]), p, prediction_data=True)
        replicas.append(hdbscan.approximate_predict(replica, X)[0])
    _, scores = filtrar_estabilidad(modelo.labels_, replicas, 0.6)
    return modelo.labels_, scores


def tarea(args):
    hipotesis, row, datos, remuestreos = args
    X, obs = datos
    p, seed = parametros(row), int(row['semilla_nsga'])
    base = {'corrida': int(row['corrida']), 'semilla_muestra': int(row['semilla_muestra']), 'semilla_nsga': seed}
    if hipotesis == 'H1':
        mask, umbral = umbral_observaciones(obs)
        X = X[mask]
        labels, scores = estabilidad(X, p, seed, remuestreos, True)
        return dict(base, n=len(obs), fraccion_3_4=float(np.mean((obs >= 3) & (obs <= 4))), fraccion_5_7=float(np.mean((obs >= 5) & (obs <= 7))), fraccion_8_mas=float(np.mean(obs >= 8)), umbral=umbral, n_filtrado=len(X), jaccard=json.dumps(scores), sobreviven_06=contar_supervivientes(scores)[2])
    if hipotesis == 'H2':
        labels, scores = estabilidad(X, p, seed, remuestreos, True)
        return dict(base, dbcv_canonica=dbcv_canonica(X, labels), n_clusters=len(set(labels) - {-1}), ruido=float(np.mean(labels == -1)), jaccard=json.dumps(scores))
    _, con = estabilidad(X, p, seed, remuestreos, True)
    _, sin = estabilidad(X, p, seed, remuestreos, False)
    if con.keys() != sin.keys():
        raise ValueError('Etiquetas originales inconsistentes')
    return dict(base, con_reemplazo=json.dumps(con), sin_reemplazo=json.dumps(sin), diferencia_sin_menos_con=json.dumps({k: sin[k] - con[k] for k in con}))


def main():
    salida = Path('results/stage1b_diagnostico_teacher')
    salida.mkdir(parents=True, exist_ok=True)
    elegidas = pd.read_csv('results/stage1b_teacher/elegidas.csv', float_precision='round_trip')
    if not (salida / 'H3.csv').exists():
        filas = []
        for _, row in elegidas.iterrows():
            scores = {k: v['media'] for k, v in json.loads(row.jaccard_por_cluster).items()}
            filas.append(dict(corrida=int(row.corrida), **dict(zip(('umbral_04', 'umbral_05', 'umbral_06'), contar_supervivientes(scores)))))
        pd.DataFrame(filas).to_csv(salida / 'H3.csv', index=False)
    pendientes = [h for h in ('H1', 'H2', 'H4') if not (salida / f'{h}.csv').exists()]
    if not pendientes:
        return
    cfg = cargar()
    if any(a >= 2023 or a == 2021 for a in cfg['anios']['entrenamiento']):
        raise ValueError('Año de entrenamiento prohibido')
    Z, meta, scaler, _ = crear_muestra(cfg)
    variables, obs = reconstruir(cfg, meta)
    estandar = scaler.transform(variables)
    blocks = pd.factorize(pd.MultiIndex.from_frame(meta[['bloque_x', 'bloque_y']]))[0]
    muestras = {}
    for seed in cfg['muestreo']['semillas_muestra_descubrimiento']:
        idx = stratified_by_block(np.arange(len(Z)), blocks, cfg['muestreo']['px_descubrimiento'], np.random.default_rng(seed))
        orden = np.lexsort(Z[idx].T[::-1])
        idx = idx[orden]
        muestras[seed] = (Z[idx], estandar[idx], obs[idx])
    remuestreos = cfg['teacher']['estabilidad']['remuestreos']
    for h in pendientes:
        args = []
        for _, row in elegidas.iterrows():
            z, x, observaciones = muestras[int(row.semilla_muestra)]
            matriz = canonico(x) if h == 'H2' else z
            args.append((h, row.to_dict(), (matriz, observaciones), remuestreos))
        print(f'{h}: iniciando {len(args)} corridas', flush=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            filas = list(pool.map(tarea, args))
        temporal = salida / f'{h}.tmp'
        pd.DataFrame(filas).to_csv(temporal, index=False)
        temporal.replace(salida / f'{h}.csv')
        print(f'{h}: terminado', flush=True)
    (salida / 'resumen.json').write_text(json.dumps({'alcance': 'San Cristóbal, exploratorio', 'sin_reemplazo': '63 % ≈ 1 − 1/e', 'remuestreos': remuestreos}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
