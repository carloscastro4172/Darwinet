"""Comparación exploratoria DV9; los resultados no seleccionan un teacher."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import DBSCAN, KMeans, SpectralClustering
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from .muestra_1b import crear_muestra
from .split import stratified_by_block
from .stage1b_config import cargar
from .teacher_1b import dbcv_canonica, filtrar_estabilidad

METODOS = ('kmeans', 'spectral', 'dbscan', 'autoencoder_kmeans')
SALIDA = Path('results/stage1b_ensemble')


def copia_nula(X, rng):
    return np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])


def remuestrear(n, rng):
    return rng.integers(0, n, size=n)


def silhouette_sin_ruido(X, labels):
    mask = labels != -1
    n = len(set(labels[mask]))
    return float(silhouette_score(X[mask], labels[mask])) if 2 <= n < mask.sum() else float('nan')


def elegir_kmeans(X, seed):
    opciones = []
    for k in range(2, 11):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        opciones.append((silhouette_score(X, labels), k, labels))
    _, k, labels = max(opciones, key=lambda x: x[0])
    return k, labels


def codificar(ajuste, original, seed):
    # Arquitectura y entrenamiento fijados para DV9: 5-10-2-10-5, 100 épocas, Adam.
    torch.manual_seed(seed)
    modelo = torch.nn.Sequential(torch.nn.Linear(5, 10), torch.nn.ReLU(), torch.nn.Linear(10, 2),
                                 torch.nn.Linear(2, 10), torch.nn.ReLU(), torch.nn.Linear(10, 5))
    optimizador = torch.optim.Adam(modelo.parameters(), lr=0.001)
    tensor = torch.as_tensor(ajuste, dtype=torch.float32)
    for _ in range(100):
        optimizador.zero_grad()
        perdida = torch.nn.functional.mse_loss(modelo(tensor), tensor)
        perdida.backward()
        optimizador.step()
    with torch.no_grad():
        return modelo[:3](tensor).numpy(), modelo[:3](torch.as_tensor(original, dtype=torch.float32)).numpy()


def ajustar(metodo, X, config, seed):
    if metodo in ('kmeans', 'autoencoder_kmeans'):
        modelo = KMeans(n_clusters=int(config), n_init=10, random_state=seed).fit(X)
        return modelo.labels_, modelo
    if metodo == 'spectral':
        modelo = SpectralClustering(n_clusters=int(config), affinity='rbf', random_state=seed, n_init=10)
        return modelo.fit_predict(X), modelo
    modelo = DBSCAN(eps=float(config), min_samples=5).fit(X)
    return modelo.labels_, modelo


def elegir(metodo, X, seed):
    if metodo in ('kmeans', 'autoencoder_kmeans'):
        k, labels = elegir_kmeans(X, seed)
        return k, labels, float(silhouette_score(X, labels))
    opciones = []
    for config in (range(2, 11) if metodo == 'spectral' else np.linspace(0.1, 1.0, 10)):
        labels, _ = ajustar(metodo, X, config, seed)
        score = silhouette_sin_ruido(X, labels)
        if np.isfinite(score):
            opciones.append((score, config, labels))
    if not opciones:
        raise ValueError(f'{metodo}: ninguna configuración tiene silhouette válida')
    score, config, labels = max(opciones, key=lambda x: x[0])
    return float(config) if metodo == 'dbscan' else int(config), labels, score


def predecir(metodo, modelo, ajuste, original, labels, config):
    if metodo in ('kmeans', 'autoencoder_kmeans'):
        return modelo.predict(original)
    if metodo == 'spectral':
        # Spectral no predice: asignar la etiqueta del vecino más cercano del remuestreo.
        vecinos = NearestNeighbors(n_neighbors=1).fit(ajuste)
        return labels[vecinos.kneighbors(original, return_distance=False)[:, 0]]
    # DBSCAN asigna al núcleo más cercano solo dentro de eps; el resto es ruido.
    if not len(modelo.core_sample_indices_):
        return np.full(len(original), -1, dtype=int)
    vecinos = NearestNeighbors(n_neighbors=1).fit(modelo.components_)
    dist, idx = vecinos.kneighbors(original)
    return np.where(dist[:, 0] <= config, labels[modelo.core_sample_indices_[idx[:, 0]]], -1)


def evaluar(metodo, X, seed, remuestreos, umbral):
    espacio = codificar(X, X, seed)[0] if metodo == 'autoencoder_kmeans' else X
    config, labels, silueta = elegir(metodo, espacio, seed)
    rng = np.random.default_rng(seed)
    replicas = []
    for i in range(remuestreos):
        idx = remuestrear(len(X), rng)
        ajuste, original = (codificar(X[idx], X, seed + i + 1) if metodo == 'autoencoder_kmeans' else (X[idx], X))
        replica, modelo = ajustar(metodo, ajuste, config, seed + i + 1)
        replicas.append(predecir(metodo, modelo, ajuste, original, replica, config))
    final, scores = filtrar_estabilidad(labels, replicas, umbral)
    return {'configuracion': config, 'n_clusters_original': len(scores),
            'n_clusters_stable': sum(v >= umbral for v in scores.values()),
            'jaccard_promedio': json.dumps(scores, sort_keys=True),
            'dbcv_canonica': dbcv_canonica(X, final), 'silhouette_original': silueta}


def escribir_resumen():
    resumen = {}
    for metodo in METODOS:
        ruta = SALIDA / f'{metodo}_resultados.csv'
        if not ruta.exists():
            continue
        df = pd.read_csv(ruta)
        resumen[metodo] = {}
        for sufijo, nombre in (('', 'real'), ('_nulo', 'nulo')):
            resumen[metodo][nombre] = {c: float(df[c + sufijo].median()) for c in
                                        ('n_clusters_original', 'n_clusters_stable', 'dbcv_canonica', 'silhouette_original')}
            resumen[metodo][nombre]['configuracion_por_muestra'] = df['configuracion' + sufijo].tolist()
            scores = [json.loads(v) for v in df['jaccard_promedio' + sufijo]]
            resumen[metodo][nombre]['jaccard_promedio_por_muestra'] = scores
            medias = [float(np.mean(list(v.values()))) for v in scores if v]
            resumen[metodo][nombre]['mediana_jaccard_promedio'] = float(np.median(medias)) if medias else None
    (SALIDA / 'resumen.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False, allow_nan=False))
    if len(resumen) != len(METODOS):
        return
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    for ax, metodo in zip(axes, METODOS):
        real, nulo = resumen[metodo]['real'], resumen[metodo]['nulo']
        pos = np.arange(2)
        ax.bar(pos - .18, [real['n_clusters_original'], nulo['n_clusters_original']], .36, label='Originales')
        ax.bar(pos + .18, [real['n_clusters_stable'], nulo['n_clusters_stable']], .36, label='Estables')
        ax.set_xticks(pos, ['Real', 'Nulo'])
        ax.set_title(metodo)
    axes[0].set_ylabel('Mediana de clústeres (5 muestras)')
    axes[0].legend()
    fig.tight_layout()
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    fig.savefig('results/figures/1b_ensemble_comparacion.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metodo', choices=METODOS, action='append')
    args = parser.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    cfg = cargar()
    if any(a >= 2023 or a == 2021 for a in cfg['anios']['entrenamiento']):
        raise ValueError('Año de entrenamiento prohibido')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        Z, meta, _, _ = crear_muestra(cfg)
        blocks = pd.factorize(pd.MultiIndex.from_frame(meta[['bloque_x', 'bloque_y']]))[0]
        for metodo in args.metodo or METODOS:
            filas = []
            for seed in cfg['muestreo']['semillas_muestra_descubrimiento']:
                parcial = SALIDA / f'{metodo}_muestra_{seed}.json'
                if parcial.exists():
                    filas.append(json.loads(parcial.read_text()))
                    continue
                print(f'{metodo}: muestra {seed}', flush=True)
                idx = stratified_by_block(np.arange(len(Z)), blocks, cfg['muestreo']['px_descubrimiento'], np.random.default_rng(seed))
                X = Z[idx][np.lexsort(Z[idx].T[::-1])]
                nulo = copia_nula(X, np.random.default_rng(seed))
                params = (seed, cfg['teacher']['estabilidad']['remuestreos'], cfg['teacher']['estabilidad']['jaccard_umbral'])
                real = evaluar(metodo, X, *params)
                null = evaluar(metodo, nulo, *params)
                fila = {'semilla_muestra': seed, **real, **{f'{k}_nulo': v for k, v in null.items()}}
                parcial.write_text(json.dumps(fila, ensure_ascii=False, allow_nan=False))
                filas.append(fila)
            df = pd.DataFrame(filas)
            df.to_csv(SALIDA / f'{metodo}_resultados.csv', index=False)
            cols = ['semilla_muestra'] + [c for c in df if c.endswith('_nulo')]
            df[cols].rename(columns=lambda c: c.removesuffix('_nulo')).to_csv(SALIDA / f'nulo_{metodo}_resultados.csv', index=False)
            escribir_resumen()
            print(f'{metodo}: terminado', flush=True)


if __name__ == '__main__':
    main()
