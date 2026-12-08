"""Diagnóstico preregistrado del teacher DV11."""
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from .ensemble_1b import copia_nula
from .mapping import map_clusters
from .muestra_1b import crear_muestra
from .split import stratified_by_block
from .stage1b_config import cargar
from .teacher_1b import filtrar_estabilidad

SALIDA = Path('results/stage1b_dv11')
FIGURAS = Path('results/figures')
CLASES = ('suelo_roca', 'vegetacion', 'agua')


def validar_semillas(cfg):
    """Rechaza las semillas reservadas y duplicadas."""
    semillas = cfg['semillas_muestra']
    if len(set(semillas)) != len(semillas) or any(s < 0 or s in range(5) or s in range(200, 220) or s == cfg['semilla_comun_ari'] or s >= cfg['semilla_remuestreo_base'] for s in semillas):
        raise ValueError('Colisión de semilla de muestra con semillas reservadas')


def validar_entrada(z):
    """Exige las cinco componentes de la matriz congelada."""
    if z.ndim != 2 or z.shape[1] != 5 or not np.isfinite(z).all():
        raise ValueError('Se requieren cinco componentes PCA finitas')


def ajustar(x, cfg, semilla):
    """Ajusta K-Means con el k registrado."""
    if cfg['k'] != 3:
        raise ValueError('DV11 requiere k = 3')
    return KMeans(n_clusters=cfg['k'], n_init=10, random_state=semilla).fit(x)


def estabilidad(x, modelo, cfg, semilla):
    """Remuestrea con reemplazo y calcula Jaccard por clúster."""
    rng = np.random.default_rng(semilla + cfg['semilla_remuestreo_base'])
    replicas = []
    for i in range(cfg['remuestreos']):
        indices = rng.integers(0, len(x), len(x))
        replicas.append(ajustar(x[indices], cfg, semilla + i + 1).predict(x))
    _, scores = filtrar_estabilidad(modelo.labels_, replicas, cfg['umbral_jaccard'])
    return [{'semilla': semilla, 'cluster': c, 'jaccard': v, 'conservado': v >= cfg['umbral_jaccard']} for c, v in scores.items()]


def nombrar(labels, referencia, meta, bloques, k, umbral):
    """Asigna nombres con referencias de bloques de entrenamiento exclusivamente."""
    permitidos = pd.MultiIndex.from_frame(bloques.loc[bloques.grupo == 'entrenamiento', ['bloque_x', 'bloque_y']])
    mask = pd.MultiIndex.from_frame(meta[['bloque_x', 'bloque_y']]).isin(permitidos)
    mapping, tabla = map_clusters(np.asarray(labels)[mask], np.asarray(referencia)[mask], k)
    tabla = tabla.rename(columns={'class': 'clase_id', 'purity': 'pureza'})
    tabla['clase'] = [CLASES[c] if c >= 0 and p >= umbral else f'sin nombre {i}' for i, (c, p) in enumerate(zip(mapping, tabla.pureza))]
    return tabla


def criterios(real, nulo, ari, clases, cfg):
    """Evalúa los cuatro criterios preregistrados."""
    c = cfg['criterios']
    completos = int(real.groupby('semilla').conservado.sum().eq(cfg['k']).sum())
    r = real.loc[real.conservado, 'jaccard']
    n = nulo.loc[nulo.conservado, 'jaccard']
    mr = float(r.median()) if len(r) else None
    mn = float(n.median()) if len(n) else None
    resultado = {
        'C1': {'valor': completos, 'cumple': completos >= c['c1_muestras_minimas']},
        'C2': {'valor': float(ari), 'cumple': ari >= c['c2_ari_minimo']},
        'C3': {'valor': {'real': mr, 'nulo': mn}, 'cumple': mr is not None and mn is not None and mr > mn},
        'C4': {'valor': int(clases), 'cumple': clases >= c['c4_clases_minimas']},
    }
    resultado['veredicto'] = 'teacher DV11 validado' if all(v['cumple'] for v in resultado.values()) else 'teacher DV11 no validado; resultados descriptivos'
    return resultado


def referencia_worldcover(cfg, meta):
    """Lee las fracciones puras de WorldCover en coordenadas de entrenamiento."""
    with rasterio.open(cfg['particiones']['sc']['escena_stage1']) as src:
        if str(src.crs) != cfg['islas']['crs'][cfg['islas']['calibracion']]:
            raise ValueError('CRS de WorldCover incompatible')
        valores = np.array(list(src.sample(zip(meta.x, meta.y), indexes=[9, 10, 11], masked=True)).copy(), dtype=float)
    validos = np.isfinite(valores).all(axis=1) & (valores.min(axis=1) >= 0)
    etiquetas = valores.argmax(axis=1)
    etiquetas[~validos | (valores.max(axis=1) < 100 * cfg['nombrado']['pureza_referencia'])] = -1
    return etiquetas


def guardar_json(nombre, datos):
    """Guarda resultados JSON sin valores no finitos."""
    (SALIDA / nombre).write_text(json.dumps(datos, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def ejecutar(cfg):
    """Ejecuta las cinco muestras y guarda resultados reproducibles."""
    dv = cfg['teacher_dv11']
    validar_semillas(dv)
    if any(a == 2021 or a >= 2023 for a in cfg['anios']['entrenamiento']):
        raise ValueError('Año de entrenamiento prohibido')
    SALIDA.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        z, meta, _, _ = crear_muestra(cfg)
        validar_entrada(z)
        bloques = pd.read_csv(cfg['particiones']['archivos_congelados']['sc'])
        permitidos = pd.MultiIndex.from_frame(bloques.loc[bloques.grupo == 'entrenamiento', ['bloque_x', 'bloque_y']])
        if not pd.MultiIndex.from_frame(meta[['bloque_x', 'bloque_y']]).isin(permitidos).all():
            raise ValueError('La matriz incluye bloques fuera de entrenamiento')
        ids = pd.factorize(pd.MultiIndex.from_frame(meta[['bloque_x', 'bloque_y']]))[0]
        comun = stratified_by_block(np.arange(len(z)), ids, dv['n_muestra'], np.random.default_rng(dv['semilla_comun_ari']))
        muestras, reales, nulos, filas, modelos = {}, [], [], [], {}
        for semilla in dv['semillas_muestra']:
            idx = stratified_by_block(np.arange(len(z)), ids, dv['n_muestra'], np.random.default_rng(semilla))
            muestras[str(semilla)] = idx.tolist()
            x = z[idx]
            modelo = ajustar(x, dv, semilla)
            modelos[semilla] = modelo
            real = estabilidad(x, modelo, dv, semilla)
            xn = copia_nula(x, np.random.default_rng(semilla + dv['semilla_nulo_base']))
            nulo = estabilidad(xn, ajustar(xn, dv, semilla), dv, semilla)
            reales.extend(real)
            nulos.extend(nulo)
            reparto = meta.iloc[idx].assign(cluster=modelo.labels_).groupby(['cluster', 'bloque_x', 'bloque_y']).size().reset_index(name='n').to_dict('records')
            filas.append({'semilla': semilla, 'k': dv['k'], 'n_init': 10, 'silueta': silhouette_score(x, modelo.labels_), 'davies_bouldin': davies_bouldin_score(x, modelo.labels_), 'calinski_harabasz': calinski_harabasz_score(x, modelo.labels_), 'jaccard_medio': np.mean([v['jaccard'] for v in real]), 'reparto_bloques': json.dumps(reparto)})
        pred = {s: m.predict(z[comun]) for s, m in modelos.items()}
        pares = [{'semilla_1': a, 'semilla_2': b, 'ari': float(adjusted_rand_score(pred[a], pred[b]))} for a, b in combinations(modelos, 2)]
        mediana = float(np.median([p['ari'] for p in pares]))
        medianas = {s: float(np.median([p['ari'] for p in pares if s in (p['semilla_1'], p['semilla_2'])])) for s in modelos}
        elegida = min(modelos, key=lambda s: (-medianas[s], s))
        labels = modelos[elegida].predict(z)
        tabla = nombrar(labels, referencia_worldcover(cfg, meta), meta, bloques, dv['k'], dv['criterios']['nombrado_pureza'])
        real_df, nulo_df = pd.DataFrame(reales), pd.DataFrame(nulos)
        clases = tabla.loc[~tabla.clase.str.startswith('sin nombre '), 'clase'].nunique()
        guardar_json('muestras.json', {'n_muestra': dv['n_muestra'], 'muestras': muestras, 'indices_comun_ari': comun.tolist()})
        guardar_json('acuerdo.json', {'pares': pares, 'mediana': mediana, 'medianas_por_muestra': medianas, 'semilla_elegida': elegida})
        guardar_json('criterios.json', criterios(real_df, nulo_df, mediana, clases, dv))
        real_df.to_csv(SALIDA / 'estabilidad.csv', index=False)
        nulo_df.to_csv(SALIDA / 'nulo.csv', index=False)
        pd.DataFrame(filas).to_csv(SALIDA / 'elegidas.csv', index=False)
        tabla.to_csv(SALIDA / 'nombrado.csv', index=False)
        meta.iloc[muestras[str(elegida)]][['x', 'y']].assign(cluster=modelos[elegida].labels_).to_csv(SALIDA / 'mapa.csv', index=False)


def graficar():
    """Dibuja y guarda las figuras a partir de los resultados escritos."""
    FIGURAS.mkdir(parents=True, exist_ok=True)
    real = pd.read_csv(SALIDA / 'estabilidad.csv')
    nulo = pd.read_csv(SALIDA / 'nulo.csv')
    acuerdo = json.loads((SALIDA / 'acuerdo.json').read_text())
    mapa = pd.read_csv(SALIDA / 'mapa.csv')
    nombres = pd.read_csv(SALIDA / 'nombrado.csv')
    fig, ax = plt.subplots(figsize=(8, 4))
    for cluster, grupo in real.groupby('cluster'):
        ax.plot(grupo.semilla, grupo.jaccard, marker='o', label=f'Clúster {cluster}')
    ax.set(xlabel='Semilla', ylabel='Jaccard medio', title='Estabilidad por clúster'); ax.legend(); fig.tight_layout()
    fig.savefig(FIGURAS / 'dv11_estabilidad.png', dpi=150)
    fig, ax = plt.subplots(); ax.boxplot([real.jaccard, nulo.jaccard], tick_labels=['Real', 'Nulo']); ax.set(ylabel='Jaccard medio', title='Estabilidad real y nulo'); fig.tight_layout(); fig.savefig(FIGURAS / 'dv11_nulo.png', dpi=150)
    fig, ax = plt.subplots(figsize=(9, 4)); pares = acuerdo['pares']; ax.bar([f"{p['semilla_1']}–{p['semilla_2']}" for p in pares], [p['ari'] for p in pares]); ax.tick_params(axis='x', rotation=45); ax.set(ylabel='ARI', title='Acuerdo por pares'); fig.tight_layout(); fig.savefig(FIGURAS / 'dv11_ari.png', dpi=150)
    fig, ax = plt.subplots(); ax.scatter(mapa.x, mapa.y, c=mapa.cluster, s=2, cmap='tab10'); ax.set(xlabel='Este (m)', ylabel='Norte (m)', title='Muestra elegida'); ax.set_aspect('equal'); fig.tight_layout(); fig.savefig(FIGURAS / 'dv11_mapa.png', dpi=150)
    fig, ax = plt.subplots(); ax.bar(nombres.cluster.astype(str), nombres.pureza); ax.set(xlabel='Clúster', ylabel='Pureza', title='Nombrado con WorldCover'); fig.tight_layout(); fig.savefig(FIGURAS / 'dv11_pureza.png', dpi=150)
    return plt.gcf()


def main():
    """Ejecuta DV11 con el YAML de la etapa."""
    ejecutar(cargar())
    print(json.loads((SALIDA / 'criterios.json').read_text())['veredicto'])


if __name__ == '__main__':
    main()
