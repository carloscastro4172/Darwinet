"""Descriptivos reproducibles para DV10-A/B sobre bloques de entrenamiento."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

from . import diagnostico_dv10 as dv
from .muestra_1b import cargar_compuesto, crear_muestra, mascara_valida
from .data import coastal_zone
from .split import block_indices
from .stage1b_config import cargar


def matriz_mmd(z, anios, n_por_anio=500, semilla=0):
    rng = np.random.default_rng(semilla)
    clases = np.unique(anios)
    grupos = [z[rng.choice(np.flatnonzero(anios == a), min(n_por_anio, np.sum(anios == a)), replace=False)] for a in clases]
    if len({len(g) for g in grupos}) != 1:
        raise ValueError('Se necesitan muestras equilibradas')
    dist = pdist(np.concatenate(grupos), metric='euclidean')
    mediana = np.median(dist)
    if mediana == 0:
        raise ValueError('La mediana de distancias es cero')
    k = lambda a, b: np.exp(-cdist(a, b, 'sqeuclidean') / (2 * mediana ** 2)).mean()
    valores = np.zeros((len(clases), len(clases)))
    for i, j in combinations(range(len(clases)), 2):
        valores[i, j] = valores[j, i] = k(grupos[i], grupos[i]) + k(grupos[j], grupos[j]) - 2 * k(grupos[i], grupos[j])
    return pd.DataFrame(valores, index=clases, columns=clases)


def desplazamientos(x, anios, grupos, variables, remuestreos=1000, semilla=0):
    _, inv = np.unique(grupos, return_inverse=True)
    n = np.bincount(inv)
    picks = np.random.default_rng(semilla).integers(len(n), size=(remuestreos, len(n)))
    denominador = n[picks].sum(axis=1)
    filas = []
    for i, j in combinations(range(len(anios)), 2):
        delta = x[j] - x[i]
        for v, nombre in enumerate(variables):
            sums = np.bincount(inv, weights=delta[:, v], minlength=len(n))
            valores = sums[picks].sum(axis=1) / denominador
            lo, hi = np.quantile(valores, [.025, .975])
            filas.append((anios[i], anios[j], nombre, len(inv), len(n), delta[:, v].mean(), lo, hi))
    return pd.DataFrame(filas, columns=['anio_a', 'anio_b', 'variable', 'n_coordenadas', 'n_bloques', 'media', 'ic_inferior', 'ic_superior'])



def cobertura_excluidos(cfg):
    import rasterio
    filas = []
    for anio in cfg['anios']['excluido_entrenamiento_y_pca']:
        for temporada in ('calida', 'garua'):
            ruta = dv.guardar_ruta(Path('data/interim/1b') / f'san_cristobal_{anio}_{temporada}.tif', ajuste=False)
            with rasterio.open(ruta) as src:
                obs = src.read(7, masked=True).astype(float).filled(np.nan)
            filas.append({'anio': anio, 'temporada': temporada, 'n_obs_disponible': int(np.isfinite(obs).sum()), 'n_obs_al_menos_3': int((obs >= cfg['composicion']['min_observaciones_por_pixel_temporada_anio']).sum()), 'pixeles_validos_dos_temporadas_entrenamiento': None})
    return filas

def generar():
    import matplotlib.pyplot as plt

    out, figs = Path('results/dv10_diagnostico'), Path('results/figures')
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    cfg = cargar('configs/stage1b.yaml')
    anios = cfg['anios']['entrenamiento']
    variables = pd.read_csv('results/dv10_referencia_pca/media_escala.csv').variable.tolist()
    with threadpool_limits(1):
        z, meta, scaler, pca = crear_muestra(cfg)
        x = dv.recuperar_muestra(cfg, meta)
        if not np.allclose(pca.components_, pd.read_csv('results/dv10_referencia_pca/componentes.csv', index_col=0).to_numpy(), atol=1e-6):
            raise ValueError('La PCA no coincide con la referencia congelada')
        fig, axs = plt.subplots(2, 6, figsize=(18, 6), constrained_layout=True)
        for i, ax in enumerate(axs.flat):
            ax.hist(x[:, i], bins=100, density=True)
            ax.set_title(variables[i]); ax.set_xlabel('Reflectancia física')
        fig.savefig(figs / 'dv10_histogramas_reflectancia.png', dpi=150); plt.close(fig)
        rng = np.random.default_rng(0)
        n = min(500, min((meta.anio == a).sum() for a in anios))
        idx = np.concatenate([rng.choice(np.flatnonzero(meta.anio.to_numpy() == a), n, replace=False) for a in anios])
        fig, axs = plt.subplots(5, 5, figsize=(12, 12), constrained_layout=True)
        colores = plt.cm.tab10(np.linspace(0, 1, len(anios)))
        for i in range(5):
            for j in range(5):
                ax = axs[i, j]
                for a, color in zip(anios, colores):
                    puntos = idx[meta.anio.to_numpy()[idx] == a]
                    if i == j:
                        ax.hist(z[puntos, j], bins=30, histtype='step', color=color)
                    else:
                        ax.scatter(z[puntos, j], z[puntos, i], s=2, alpha=.3, color=color, label=str(a))
                if i == 4: ax.set_xlabel(f'PC{j+1}')
                if j == 0: ax.set_ylabel(f'PC{i+1}')
        axs[0, 1].legend(markerscale=4, fontsize=6)
        fig.savefig(figs / 'dv10_pairplots.png', dpi=130); plt.close(fig)
        fig, ax = plt.subplots(figsize=(13, 4), constrained_layout=True)
        im = ax.imshow(pca.components_, aspect='auto', cmap='RdBu_r', vmin=-np.abs(pca.components_).max(), vmax=np.abs(pca.components_).max())
        ax.set_xticks(range(len(variables)), variables, rotation=45, ha='right'); ax.set_yticks(range(5), [f'PC{i}' for i in range(1, 6)])
        fig.colorbar(im, ax=ax, label='Carga')
        fig.savefig(figs / 'dv10_cargas_pca.png', dpi=150); plt.close(fig)
        mmd = matriz_mmd(z, meta.anio.to_numpy())
        mmd.to_csv(out / 'mmd.csv', index_label='anio')
        w = pd.read_csv(out / 'w1_variables.csv').groupby(['anio_a', 'anio_b']).w1_entre.mean()
        wm = pd.DataFrame(0., index=anios, columns=anios)
        for (a, b), value in w.items(): wm.loc[a, b] = wm.loc[b, a] = value
        wm.to_csv(out / 'w1_matriz.csv', index_label='anio')
        fig, axs = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        for ax, matriz, titulo in zip(axs, (wm, mmd), ('W1 medio: 12 variables', 'MMD²: cinco componentes')):
            im = ax.imshow(matriz, cmap='viridis'); ax.set_title(titulo)
            ax.set_xticks(range(len(anios)), anios, rotation=45); ax.set_yticks(range(len(anios)), anios)
            fig.colorbar(im, ax=ax)
        fig.savefig(figs / 'dv10_w1_mmd.png', dpi=150); plt.close(fig)
        bloques = pd.read_csv(cfg['particiones']['archivos_congelados']['sc'])
        permitidos = set(zip(bloques.loc[bloques.grupo == 'entrenamiento', 'bloque_x'], bloques.loc[bloques.grupo == 'entrenamiento', 'bloque_y']))
        matrices, mascaras, inventario = [], [], []
        for anio in anios:
            for temporada in ('calida', 'garua'):
                dv.guardar_ruta(Path('data/interim/1b') / f'san_cristobal_{anio}_{temporada}.tif')
            c, oc, land, transform, crs = cargar_compuesto(cfg, 'san_cristobal', anio, 'calida')
            g, og, landg, tg, cg = cargar_compuesto(cfg, 'san_cristobal', anio, 'garua')
            if transform != tg or crs != cg or c.shape != g.shape:
                raise ValueError('Temporadas no alineadas')
            if matrices and (transform != transform0 or crs != crs0 or c.shape != shape0):
                raise ValueError('Años no alineados')
            transform0, crs0, shape0 = transform, crs, c.shape
            bx, by = block_indices(land.shape, transform, cfg['particiones']['bloque_m'])
            pares = np.column_stack((bx.ravel(), by.ravel()))
            unicos, inv = np.unique(pares, axis=0, return_inverse=True)
            dentro = np.array([tuple(p) in permitidos for p in unicos])[inv].reshape(land.shape)
            zona = coastal_zone(land == 1, abs(transform.a), cfg['particiones']['zona_costera_m'])
            mask = mascara_valida(cfg, c, g, oc, og, zona & dentro & np.isfinite(land) & np.isfinite(landg))
            matrices.append(np.concatenate((c, g)))
            mascaras.append(mask)
            for temporada, obs in [('calida', oc), ('garua', og)]:
                inventario.append({'anio': anio, 'temporada': temporada, 'n_obs_disponible': int(np.isfinite(obs).sum()), 'n_obs_al_menos_3': int((obs >= cfg['composicion']['min_observaciones_por_pixel_temporada_anio']).sum()), 'pixeles_validos_dos_temporadas_entrenamiento': int(mask.sum())})
        mascaras = np.stack(mascaras)
        comun = mascaras.all(axis=0)
        if not comun.any(): raise ValueError('No hay coordenadas comunes')
        grupos = np.unique(np.column_stack((bx[comun], by[comun])), axis=0, return_inverse=True)[1]
        valores = np.stack([a[:, comun].T for a in matrices])
        desplazamientos(valores, anios, grupos, variables).to_csv(out / 'desplazamientos.csv', index=False)
        inventario.extend(cobertura_excluidos(cfg))
        pd.DataFrame(inventario).to_csv(out / 'inventario.csv', index=False)
        cobertura = {'coordenadas_comunes': int(comun.sum()), 'union_validos': int(mascaras.any(axis=0).sum()), 'validos_por_anio': dict(zip(map(str, anios), map(int, mascaras.sum(axis=(1, 2)))))}
        (out / 'cobertura.json').write_text(json.dumps(cobertura, indent=2) + '\n')
        fig, axs = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
        im = axs[0].imshow(np.where(mascaras.sum(axis=0), mascaras.sum(axis=0), np.nan), vmin=1, vmax=len(anios)); fig.colorbar(im, ax=axs[0], label='Años válidos'); axs[0].set_title('Disponibilidad en bloques de entrenamiento')
        tail = np.abs(z[:, 0]) > json.loads(Path('results/dv10_referencia_pca/varianza.json').read_text())['umbral_colas_pc1']
        axs[1].scatter(meta.x, meta.y, s=.1, color='lightgray', label='Muestra'); axs[1].scatter(meta.x[tail], meta.y[tail], s=3, color='crimson', label='Cola PC1'); axs[1].set_aspect('equal'); axs[1].legend(markerscale=4); axs[1].set_title('Colas PC1 en la muestra')
        fig.savefig(figs / 'dv10_mapas.png', dpi=150); plt.close(fig)
