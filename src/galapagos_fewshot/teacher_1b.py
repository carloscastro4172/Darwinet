"""Búsqueda, estabilidad y validación del teacher de la etapa 1b."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import combinations, product
import json
import hashlib
import os
from pathlib import Path
import time

import hdbscan
from hdbscan.validity import validity_index
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize
from sklearn.metrics import adjusted_rand_score

from .discovery import HDBParams, SearchSpace, fit_hdbscan, pareto_mask
from .muestra_1b import crear_muestra
from .split import stratified_by_block
from .stage1b_config import cargar


def canonico(X):
    return np.asarray(X, dtype=np.float64)[np.lexsort(X.T[::-1])]


def dbcv_canonica(X, labels):
    order = np.lexsort(X.T[::-1])
    valor = float(validity_index(np.asarray(X[order], dtype=np.float64), np.asarray(labels[order], dtype=int)))
    if not np.isfinite(valor):
        return -1.0
    return valor


def parametros(row):
    return HDBParams(int(row['min_cluster_size']), int(row['min_samples']), float(row['cluster_selection_epsilon']), str(row['cluster_selection_method']))


class Problema(ElementwiseProblem):
    def __init__(self, X, cfg):
        super().__init__(n_var=4, n_obj=2, xl=np.zeros(4), xu=np.ones(4))
        self.X = canonico(X)
        ranges = cfg['teacher']['hdbscan_busqueda']
        self.space = SearchSpace(tuple(ranges['min_cluster_size']), tuple(ranges['min_samples']), tuple(ranges['cluster_selection_epsilon']))
        self.min_clusters = cfg['teacher']['nsga2']['min_clusters']
        self.cache = {}
        self.precargada = {}
        self.generacion = 0

    def _evaluate(self, x, out, *args, **kwargs):
        p = self.space.decode(x)
        # SearchSpace limita min_samples a min_cluster_size; DV4 elimina ese límite.
        ms = int(round(self.space.ms[0] + np.clip(x[1], 0, 1) * (self.space.ms[1] - self.space.ms[0])))
        p = HDBParams(p.min_cluster_size, ms, p.cluster_selection_epsilon, p.cluster_selection_method)
        if p not in self.cache and p in self.precargada:
            self.cache[p] = self.precargada[p].copy()
            self.cache[p]['generacion'] = self.generacion
        if p not in self.cache:
            model = fit_hdbscan(self.X, p)
            labels = model.labels_
            n = len(set(labels) - {-1})
            feasible = n >= self.min_clusters
            self.cache[p] = dict(**asdict(p), generacion=self.generacion, n_clusters=n, ruido=float(np.mean(labels == -1)), dbcv_canonica=dbcv_canonica(self.X, labels) if feasible else np.nan, relative_validity_=float(model.relative_validity_), factible=feasible)
        row = self.cache[p]
        out['F'] = [-row['dbcv_canonica'], row['ruido']] if row['factible'] else [2., 2.]


def buscar(X, cfg, seed, ruta=None, cache=None):
    problem = Problema(X, cfg)
    if cache is not None:
        problem.precargada = {parametros(row): row.to_dict() for _, row in cache.iterrows()}
    nsga = cfg['teacher']['nsga2']

    def guardar(algorithm):
        if ruta is not None:
            pendientes = [row for p, row in problem.precargada.items() if p not in problem.cache]
            df = pd.DataFrame([*problem.cache.values(), *pendientes])
            df.to_csv(ruta / 'evaluaciones.tmp', index=False)
            os.replace(ruta / 'evaluaciones.tmp', ruta / 'evaluaciones.csv')
        problem.generacion = algorithm.n_gen

    minimize(problem, NSGA2(pop_size=nsga['poblacion']), ('n_gen', nsga['generaciones'] + 1),
             seed=seed, verbose=False, callback=guardar)
    df = pd.DataFrame(problem.cache.values())
    df['en_frente'] = False
    feas = df[df.factible]
    if feas.empty:
        raise ValueError('Ninguna solución alcanzó el mínimo de clústeres')
    df.loc[feas.index[pareto_mask(np.c_[-feas.dbcv_canonica, feas.ruido])], 'en_frente'] = True
    return df


def ejecutar_corrida(X, cfg, seed, ruta, hash_config):
    ruta = Path(ruta)
    ruta.mkdir(parents=True, exist_ok=True)
    csv = ruta / 'evaluaciones.csv'
    marca = ruta / 'corrida_completa.json'
    identidad = ruta / 'config_hash.txt'
    misma_config = identidad.exists() and identidad.read_text() == hash_config
    if marca.exists():
        info = json.loads(marca.read_text())
        if misma_config and info['hash_config'] == hash_config and csv.exists():
            df = pd.read_csv(csv, float_precision='round_trip')
            modelos = [ruta / 'modelos' / f'{i}.joblib' for i in df.index[df.en_frente]]
            if (info['evaluaciones'] == len(df) and info['generaciones'] == cfg['teacher']['nsga2']['generaciones'] + 1
                    and df.generacion.nunique() == info['generaciones'] and info['frente'] == len(modelos)
                    and modelos and all(p.exists() for p in modelos)):
                return df
        marca.unlink()
    cache = pd.read_csv(csv, float_precision='round_trip') if misma_config and csv.exists() else None
    if not misma_config and csv.exists():
        csv.unlink()
    identidad.write_text(hash_config)
    df = buscar(X, cfg, seed, ruta, cache)
    directorio = ruta / 'modelos'
    directorio.mkdir(exist_ok=True)
    X = canonico(X)
    frente = df[df.en_frente]
    if df.generacion.nunique() != cfg['teacher']['nsga2']['generaciones'] + 1 or frente.empty:
        raise ValueError('Conteo de generaciones o frente inválido')
    if not df.ruido.between(0, 1).all() or not np.isfinite(df.loc[df.factible, 'dbcv_canonica']).all():
        raise ValueError('Métricas de evaluaciones inválidas')
    for i, row in frente.iterrows():
        modelo = fit_hdbscan(X, parametros(row), prediction_data=True)
        if len(modelo.labels_) != len(X) or not 0 <= row.ruido <= 1 or not np.isfinite(row.dbcv_canonica):
            raise ValueError('Modelo o métricas de frente inválidos')
        joblib.dump(modelo, directorio / f'{i}.joblib')
    df.to_csv(ruta / 'evaluaciones.tmp', index=False)
    os.replace(ruta / 'evaluaciones.tmp', csv)
    info = dict(hash_config=hash_config, generaciones=int(df.generacion.nunique()), evaluaciones=len(df),
                frente=len(frente), longitud_etiquetas=len(X), dbcv_menos_uno=int((frente.dbcv_canonica == -1).sum()))
    (ruta / 'corrida_completa.tmp').write_text(json.dumps(info, indent=2))
    os.replace(ruta / 'corrida_completa.tmp', marca)
    return pd.read_csv(csv, float_precision='round_trip')


def elegir(rows):
    return min(range(len(rows)), key=lambda i: (-rows[i]['mediana_ari'], rows[i]['ruido'], rows[i]['parametros']))


def mediana_ari_frentes(labels, otros, cache):
    clave = hashlib.sha256(labels.tobytes()).digest()
    valores = []
    for otro in otros:
        pareja = tuple(sorted((clave, hashlib.sha256(otro.tobytes()).digest())))
        if pareja not in cache:
            cache[pareja] = adjusted_rand_score(labels, otro)
        valores.append(cache[pareja])
    return float(np.median(valores))


def filtrar_estabilidad(labels, replicas, umbral):
    scores = {}
    for c in sorted(set(labels) - {-1}):
        a = labels == c
        valores = []
        for replica in replicas:
            valores.append(max((np.sum(a & (replica == k)) / np.sum(a | (replica == k)) for k in set(replica) - {-1}), default=0.))
        scores[int(c)] = float(np.mean(valores))
    final = labels.copy()
    for c, score in scores.items():
        if score < umbral:
            final[labels == c] = -1
    return final, scores


def veredicto(valor, cfg):
    if not np.isfinite(valor):
        valor = -1.0
    if valor <= cfg['teacher']['criterios']['criterio_1']['umbral']:
        return cfg['reglas_preregistradas']['etiqueta_si_teacher_no_valido']
    return 'teacher validado'


def _buscar_corrida(args):
    X, cfg, seed, ruta, hash_config = args
    return ejecutar_corrida(X, cfg, seed, ruta, hash_config)


def main():
    inicio = time.monotonic()
    cfg = cargar()
    Z, meta, scaler, pca = crear_muestra(cfg)
    print(f'PCA: {Z.shape}; varianza acumulada: {pca.explained_variance_ratio_.sum():.6f}', flush=True)
    blocks = pd.factorize(pd.MultiIndex.from_frame(meta[['bloque_x', 'bloque_y']]))[0]
    candidates = np.arange(len(Z))
    muestreo = cfg['muestreo']
    muestras = {}
    for seed in muestreo['semillas_muestra_descubrimiento']:
        idx = stratified_by_block(candidates, blocks, muestreo['px_descubrimiento'], np.random.default_rng(seed))
        muestras[seed] = canonico(Z[idx])
    comun_cfg = muestreo['muestra_comun_ari']
    idx = stratified_by_block(candidates, blocks, comun_cfg['px'], np.random.default_rng(comun_cfg['semilla']))
    comun = canonico(Z[idx])
    corridas = list(product(muestreo['semillas_muestra_descubrimiento'], cfg['teacher']['nsga2']['semillas']))
    salida = Path('results/stage1b_teacher')
    hash_config = hashlib.sha256(Path('configs/stage1b.yaml').read_bytes()).hexdigest()
    rutas = [salida / 'corridas' / f'seed{s}_muestra{m}' for m, s in corridas]
    # La DBCV materializa matrices cuadráticas; limitar procesos evita agotar la memoria.
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        resultados = []
        for df in pool.map(_buscar_corrida, [(muestras[m], cfg, s, ruta, hash_config) for (m, s), ruta in zip(corridas, rutas)]):
            resultados.append(df)
            print(f'Búsqueda: {len(resultados)}/{len(corridas)} corridas', flush=True)
    resultados = [pd.read_csv(ruta / 'evaluaciones.csv', float_precision='round_trip') for ruta in rutas]
    (salida / 'resumen_validacion.json').write_text(json.dumps({ruta.name: json.loads((ruta / 'corrida_completa.json').read_text()) for ruta in rutas}, indent=2))
    print(f'Búsquedas terminadas: {sum(map(len, resultados))} evaluaciones', flush=True)
    predicciones = []
    for (m, _), df, ruta in zip(corridas, resultados, rutas):
        predicciones.append({i: hdbscan.approximate_predict(joblib.load(ruta / 'modelos' / f'{i}.joblib'), comun)[0]
                            for i, row in df[df.en_frente].iterrows()})
    elegidas, modelos, finales_comun = [], [], []
    cache_ari = {}
    for corrida, ((m, s), df) in enumerate(zip(corridas, resultados)):
        indices = list(predicciones[corrida])
        opciones = []
        for i in indices:
            row = df.loc[i]
            otros = (labels for j, pred in enumerate(predicciones) if j != corrida for labels in pred.values())
            mediana = mediana_ari_frentes(predicciones[corrida][i], otros, cache_ari)
            p = parametros(row)
            opciones.append(dict(mediana_ari=mediana, ruido=row.ruido, parametros=tuple(asdict(p).values())))
        selected = indices[elegir(opciones)]
        df['elegida'] = False
        df.loc[selected, 'elegida'] = True
        row = df.loc[selected]
        p = parametros(row)
        X = muestras[m]
        model = joblib.load(rutas[corrida] / 'modelos' / f'{selected}.joblib')
        rng = np.random.default_rng(s)
        replicas = []
        for _ in range(cfg['teacher']['estabilidad']['remuestreos']):
            boot = canonico(X[rng.integers(0, len(X), len(X))])
            replica = fit_hdbscan(boot, p, prediction_data=True)
            replicas.append(hdbscan.approximate_predict(replica, X)[0])
        labels, scores = filtrar_estabilidad(model.labels_, replicas, cfg['teacher']['estabilidad']['jaccard_umbral'])
        descartados = [k for k, v in scores.items() if v < cfg['teacher']['estabilidad']['jaccard_umbral']]
        pred = hdbscan.approximate_predict(model, comun)[0]
        pred[np.isin(pred, descartados)] = -1
        finales_comun.append(pred)
        modelos.append(dict(modelo=model, clusters_descartados=descartados, scaler=scaler, pca=pca, semilla_muestra=m, semilla_nsga=s))
        umbral = cfg['teacher']['estabilidad']['jaccard_umbral']
        elegidas.append(dict(corrida=corrida, semilla_muestra=m, semilla_nsga=s, **asdict(p), dbcv_canonica=dbcv_canonica(X, labels), relative_validity_=float(model.relative_validity_), ruido=float(np.mean(labels == -1)), n_clusters=len(set(labels) - {-1}), mediana_ari=opciones[indices.index(selected)]['mediana_ari'], jaccard_por_cluster=json.dumps({k: {'media': v, 'conservado': v >= umbral} for k, v in scores.items()})))
        print(f'Estabilidad: corrida {corrida + 1}/{len(corridas)}', flush=True)
    pares = [adjusted_rand_score(a, b) for a, b in combinations(finales_comun, 2)]
    ari_final = [float(np.median([adjusted_rand_score(a, b) for j, b in enumerate(finales_comun) if i != j])) for i, a in enumerate(finales_comun)]
    mejor = max(range(len(ari_final)), key=lambda i: (ari_final[i], -i))
    elegidas[mejor]['teacher_fase_2'] = True
    for i, row in enumerate(elegidas):
        row.setdefault('teacher_fase_2', False)
        row['ari_final_mediana'] = ari_final[i]
    X = muestras[corridas[mejor][0]]
    model = modelos[mejor]['modelo']
    labels = model.labels_.copy()
    labels[np.isin(labels, modelos[mejor]['clusters_descartados'])] = -1
    sens = []
    for seed in cfg['teacher']['criterios']['sensibilidad']['semillas']:
        permutation = np.random.default_rng(seed).permutation(len(X))
        sens.append(dbcv_canonica(X[permutation], labels[permutation]))
    criterio1 = float(np.median([r['dbcv_canonica'] for r in elegidas]))
    criterio2 = float(np.median(pares))
    resumen = {'criterio_1': {'valor': criterio1, 'veredicto': veredicto(criterio1, cfg)},
               'criterio_2': {'valor': criterio2, 'valido': criterio2 >= cfg['teacher']['criterios']['criterio_2']['umbral']},
               'secundaria': [r['relative_validity_'] for r in elegidas],
               'sensibilidad': {'valores': sens, 'media': float(np.mean(sens)), 'nota': 'Con orden canónico mide determinismo, no sensibilidad real.'},
               'decisiones': ['DV4.1', 'DV4.2', 'DV4.3', 'DV4.4', 'DV4.5', 'DV4.6', 'DV4.7'],
               'teacher_fase_2': mejor, 'componentes_pca': Z.shape[1], 'filas_entrenamiento': len(Z), 'segundos': time.monotonic() - inicio}
    salida = Path('results/stage1b_teacher')
    salida.mkdir(parents=True, exist_ok=True)
    for i, ((m, s), df) in enumerate(zip(corridas, resultados)):
        df.insert(0, 'corrida', i)
        df.insert(1, 'semilla_nsga', s)
        df.insert(2, 'semilla_muestra', m)
    evaluaciones = pd.concat(resultados, ignore_index=True)
    evaluaciones.to_csv(salida / 'evaluaciones_nsga.csv', index=False)
    pd.DataFrame(elegidas).to_csv(salida / 'elegidas.csv', index=False)
    (salida / 'criterios.json').write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding='utf-8')
    joblib.dump(modelos, salida / 'teacher_corridas.joblib')
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for _, df in evaluaciones.groupby('corrida'):
        front = df[df.en_frente]
        ax[0].scatter(front.dbcv_canonica, front.ruido, s=12, alpha=.45)
    selected = evaluaciones[evaluaciones.elegida]
    ax[0].scatter(selected.dbcv_canonica, selected.ruido, marker='x', color='black', label='Elegidas')
    ax[0].set(xlabel='DBCV canónica', ylabel='Fracción de ruido', title='Frentes de Pareto')
    ax[0].legend()
    ax[1].scatter(range(len(elegidas)), [r['dbcv_canonica'] for r in elegidas])
    ax[1].axhline(0, color='black', linestyle='--')
    ax[1].set(xlabel='Corrida', ylabel='DBCV canónica', title='Soluciones finales')
    fig.tight_layout()
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    fig.savefig('results/figures/1b_teacher_pareto.png', dpi=150)
    plt.close(fig)
    print(json.dumps(resumen, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
