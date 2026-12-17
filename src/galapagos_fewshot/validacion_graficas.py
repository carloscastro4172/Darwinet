"""Figuras IEEE del diseño de puntos y de la evaluación etiquetada."""
import json
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from rasterio.windows import Window

from .dw_cubo import RAIZ
from .ieee_plots import usar_estilo_ieee, guardar
from .validacion_muestreo import estratificar


def figuras_muestreo(isla):
    usar_estilo_ieee()
    base = RAIZ / 'data/reference/validacion'
    datos = pd.read_csv(base / f'tabla_maestra_{isla}.csv')
    info = json.loads((base / f'muestreo_{isla}.json').read_text())
    rutas = [RAIZ / f'data/interim/validacion/{isla}_{info["anio"]}_{m}.tif' for m in ('dw_crudo', 'modelo')]
    fig, ax = plt.subplots(figsize=(7.16, 4.5))
    with rasterio.open(rutas[0]) as src:
        mapa = src.read(1, out_shape=(max(1, src.height//5), max(1, src.width//5)))
        bounds = src.bounds
    ax.imshow(np.ma.masked_equal(mapa, 0), extent=(bounds.left, bounds.right, bounds.bottom, bounds.top), cmap='Greys', alpha=.35, interpolation='nearest')
    for nombre, grupo in datos.groupby('estrato', sort=True):
        colores = {'E1': '#0072B2', 'E2': '#E69F00', 'E3': '#009E73', 'E4a': '#CC79A7', 'E4b': '#D55E00'}
        ax.scatter(grupo.x, grupo.y, s=5, label=nombre, color=colores[nombre])
    ax.set(xlabel='Easting (m)', ylabel='Northing (m)', title=f'{isla.title()}: sampling strata')
    ax.legend(ncol=5, fontsize=7)
    guardar(fig, f'validacion_{isla}_puntos')
    plt.close(fig)
    bordes = np.linspace(0, 90, 91)
    histogramas = np.zeros((3, len(bordes)-1), dtype=np.int64)
    with rasterio.open(rutas[0]) as dw, rasterio.open(rutas[1]) as modelo, rasterio.open(RAIZ / f'data/interim/dem30/{isla}_pendiente.tif') as pendiente:
        for fila in range(0, dw.height, 256):
            ventana = Window(0, fila, dw.width, min(256, dw.height-fila))
            estratos = estratificar(dw.read(1, window=ventana), modelo.read(1, window=ventana))
            valores = pendiente.read(1, window=ventana, masked=True).filled(np.nan)
            for i in range(3):
                histogramas[i] += np.histogram(valores[(estratos == i+1) & np.isfinite(valores)], bins=bordes)[0]
    fig, ax = plt.subplots(figsize=(7.16, 3.5))
    for i in range(3):
        total = histogramas[i].sum()
        if total:
            ax.stairs(histogramas[i] / total, bordes, label=f'E{i+1}')
    ax.set(xlabel='Slope (degrees)', ylabel='Fraction of stratum pixels', title='Slope distribution: complete strata')
    ax.legend()
    guardar(fig, f'validacion_{isla}_pendiente_estratos')
    plt.close(fig)
    return info


def figuras_evaluacion(isla, datos, resultados):
    usar_estilo_ieee()
    nombres = ('Rock', 'Vegetation', 'Water')
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.5))
    for ax, mapa in zip(axes, ('modelo', 'dw')):
        matriz = np.asarray(resultados['mapas'][mapa]['matriz_area'])
        im = ax.imshow(matriz, vmin=0, vmax=1, cmap='Blues')
        ax.set(xticks=range(3), yticks=range(3), xticklabels=nombres, yticklabels=nombres, xlabel='Reference', ylabel='Map', title=mapa.upper())
        ax.tick_params(axis='x', rotation=30)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{matriz[i,j]:.3f}', ha='center', va='center')
    fig.colorbar(im, ax=axes, fraction=.03)
    guardar(fig, f'validacion_{isla}_matrices')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.16, 3.5))
    claves = ['OA'] + [f'{m}_{i}' for m in ('UA', 'PA') for i in (1, 2, 3)]
    for offset, mapa in ((-.13, 'modelo'), (.13, 'dw')):
        for pos, clave in enumerate(claves):
            item = resultados['mapas'][mapa][clave]
            if item['estimacion'] is not None:
                v = item['estimacion']; lo, hi = item['ic95']
                ax.errorbar(pos+offset, v, yerr=[[v-lo], [hi-v]], fmt='o', color='C0' if mapa == 'modelo' else 'C1', label=mapa.upper() if pos == 0 else None)
    ax.set(xticks=range(len(claves)), xticklabels=claves, ylabel='Accuracy', ylim=(0, 1.05), title='Approximate 95% intervals')
    ax.legend()
    guardar(fig, f'validacion_{isla}_precision')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.16, 3.5))
    indices = np.arange(3)
    ancho = .24
    for offset, mapa, etiqueta in ((-ancho, 'modelo', 'Model mapped'), (0, 'dw', 'DW mapped')):
        ax.bar(indices + offset, resultados['mapas'][mapa]['area_mapeada_proporcion'], ancho, label=etiqueta)
    ref = [resultados['mapas']['dw'][f'area_referencia_{i}'] for i in (1, 2, 3)]
    valores = [v['estimacion'] for v in ref]
    ax.bar(indices + ancho, valores, ancho, label='Reference estimated')
    ax.errorbar(indices + ancho, valores, yerr=[[v['estimacion']-v['ic95'][0] for v in ref], [v['ic95'][1]-v['estimacion'] for v in ref]], fmt='none', color='black', capsize=2)
    ax.set(xticks=indices, xticklabels=nombres, ylabel='Area proportion', title='Mapped and estimated reference area')
    ax.legend()
    guardar(fig, f'validacion_{isla}_area')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.16, 3.5))
    grupos = [datos.loc[datos.estrato == 'E1', 'pendiente'].dropna(), datos.loc[datos.clase_real == 3, 'pendiente'].dropna(), datos.loc[datos.clase_real == 1, 'pendiente'].dropna()]
    for grupo, nombre in zip(grupos, ('E1', 'Reference water', 'Reference rock')):
        if len(grupo): ax.hist(grupo, bins=np.arange(0, 91, 2), density=True, histtype='step', label=nombre)
    for umbral in (5, 15): ax.axvline(umbral, linestyle='--', color='black', linewidth=.7)
    ax.set(xlabel='Slope (degrees)', ylabel='Density', title='Slope from 30 m DEM')
    ax.legend()
    guardar(fig, f'validacion_{isla}_pendiente')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.16, 3.5))
    bandas = [c for c in datos if c.startswith(('calida_', 'garua_'))]
    for clase, nombre in ((1, 'Rock'), (2, 'Vegetation'), (3, 'Water'), (4, 'Indeterminate')):
        grupo = datos[(datos.estrato == 'E1') & (datos.clase_real == clase)]
        if len(grupo) and bandas: ax.plot(range(len(bandas)), grupo[bandas].mean(), marker='o', label=f'E1: {nombre}')
    for estrato in ('E2', 'E4a'):
        grupo = datos[(datos.estrato == estrato) & datos.clase_real.notna()]
        if len(grupo) and bandas: ax.plot(range(len(bandas)), grupo[bandas].mean(), linestyle='--', label=estrato)
    ax.set(xticks=range(len(bandas)), xticklabels=bandas, ylabel='Mean reflectance', title='Reflectance by reference class')
    ax.tick_params(axis='x', rotation=60, labelsize=6)
    ax.legend()
    guardar(fig, f'validacion_{isla}_reflectancia')
    plt.close(fig)


def figuras_modelo9(isla):
    """Matrices por clase DW y errores de vegetación frente a roca."""
    from .dw_mensual import _clases
    usar_estilo_ieee()
    tabla = pd.read_csv(RAIZ / f'results/metrics/validacion_modelo9_vs_ref_{isla}.csv')
    nombres = _clases()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.5), constrained_layout=True)
    for ax, mapa in zip(axes, ('modelo', 'dw')):
        filas = tabla[(tabla.mapa == mapa) & (tabla.estrato == 'todos')].sort_values('clase9')
        conteos = filas[[f'referencia_{i}' for i in (1, 2, 3)]].to_numpy()
        total = conteos.sum(axis=1, keepdims=True)
        matriz = np.divide(conteos, total, out=np.zeros_like(conteos, dtype=float), where=total != 0)
        im = ax.imshow(matriz, vmin=0, vmax=1, cmap='Blues', aspect='auto')
        ax.set(xticks=range(3), xticklabels=('Rock', 'Vegetation', 'Water'), yticks=range(9), yticklabels=nombres, title=mapa.upper(), xlabel='Manual reference', ylabel='DW class')
        ax.tick_params(axis='x', rotation=30)
    fig.colorbar(im, ax=axes, label='Row fraction')
    guardar(fig, f'validacion_{isla}_matrices_9c')
    plt.close(fig)
    filas = tabla[(tabla.mapa == 'modelo') & (tabla.estrato == 'todos')].sort_values('clase9')
    errores = filas.roca_modelo_v2_vegetacion.to_numpy()
    fig, ax = plt.subplots(figsize=(7.16, 3.5), constrained_layout=True)
    ax.bar(nombres, errores)
    ax.tick_params(axis='x', rotation=45)
    ax.set(ylabel='Point count', title='v2 vegetation / reference rock, by nine-class prediction')
    guardar(fig, f'validacion_{isla}_errores_9c')
    plt.close(fig)
