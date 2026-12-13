"""Diagnósticos de calidad y limpieza de los cubos Dynamic World."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from .dw_cubo import RAIZ, a_tres_clases, entropia_votos, f_valid, moda_anual
from .ieee_plots import ANCHO_2COL, guardar, usar_estilo_ieee

ISLAS = ('san_cristobal', 'isabela', 'fernandina')
NOMBRES = ('San Cristóbal', 'Isabela', 'Fernandina')
CLASES = ('Water', 'Trees', 'Grass', 'Flooded vegetation', 'Crops', 'Shrub and scrub', 'Built', 'Bare', 'Snow and ice')


def _guardar_metricas(nombre, datos):
    ruta = RAIZ / 'results/metrics' / f'dw_{nombre}.json'
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def calidad():
    usar_estilo_ieee()
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    resumen, mapas, histogramas = {}, {}, {}
    for isla in ISLAS:
        resumen[isla] = {}
        archivos = sorted((RAIZ / 'data/processed/dw_cubo').glob(f'{isla}_*.npz'))
        for ruta in archivos:
            anio = ruta.stem.rsplit('_', 1)[-1]
            if int(anio) not in cfg.get('anios_protocolo', {}).get(isla, [int(anio)]):
                continue
            with np.load(ruta) as cubo:
                tierra = cubo['tierra'] if 'tierra' in cubo else cubo['conteos'].sum(axis=0) > 0
                if not tierra.any():
                    continue
                validos = f_valid(cubo['meses_validos'])
                mensual = cubo['cobertura_mensual'][:, tierra].mean(axis=1)
                resumen[isla][anio] = {'cobertura_mensual': mensual.tolist(), 'tierra': int(tierra.sum()),
                    'retenidos_tau': [int(((validos >= tau) & tierra).sum()) for tau in cfg['escalera_tau']]}
                mapas[isla] = (anio, np.where(tierra, validos, np.nan))
                votos = cubo['conteos']
                entropia = entropia_votos(votos)
                clases = moda_anual(votos)
                hist = [np.histogram(entropia[(clases == c) & tierra], bins=20, range=(0, 1))[0].tolist() for c in range(9)]
                histogramas[isla] = hist
    if not any(resumen.values()):
        print('No complete local DW cubes are available.')
        return
    _guardar_metricas('calidad', {'years': resumen, 'entropy_histograms': histogramas})
    fig, ejes = plt.subplots(1, 3, figsize=(ANCHO_2COL, 2.5), constrained_layout=True)
    for ax, isla, nombre in zip(ejes, ISLAS, NOMBRES):
        anos = list(resumen[isla]); ax.set_title(nombre)
        if anos:
            matriz = [resumen[isla][a]['cobertura_mensual'] for a in anos]
            graf = ax.imshow(matriz, aspect='auto', vmin=0, vmax=1, cmap='viridis')
            ax.set_yticks(range(len(anos)), anos); ax.set_xlabel('Month'); ax.set_xticks([0, 5, 11], [1, 6, 12])
        else:
            ax.text(.5, .5, 'No complete year', ha='center', transform=ax.transAxes)
    if any(resumen.values()): fig.colorbar(graf, ax=ejes, label='Fraction with observations')
    guardar(fig, 'dw_calidad_mensual'); plt.show()
    fig, ejes = plt.subplots(1, 3, figsize=(ANCHO_2COL, 2.5), constrained_layout=True)
    for ax, isla, nombre in zip(ejes, ISLAS, NOMBRES):
        ax.set_title(nombre)
        if isla in mapas:
            anio, mapa = mapas[isla]; graf = ax.imshow(mapa, vmin=0, vmax=1, cmap='viridis'); ax.set_xlabel(f'{anio} · column (30 m)'); ax.set_ylabel('Row (30 m)')
        else: ax.text(.5, .5, 'No complete year', ha='center', transform=ax.transAxes)
    fig.colorbar(graf, ax=ejes, label='Valid months / 12'); guardar(fig, 'dw_calidad_validez'); plt.show()
    fig, ax = plt.subplots(figsize=(ANCHO_2COL / 2, 2.6), constrained_layout=True)
    for isla, nombre in zip(ISLAS, NOMBRES):
        if isla in mapas:
            anio = mapas[isla][0]; datos = resumen[isla][anio]; ax.plot(cfg['escalera_tau'], np.array(datos['retenidos_tau']) / datos['tierra'], marker='o', label=f'{nombre} ({anio})')
    ax.set(xlabel='Quality threshold τ', ylabel='Retained land fraction'); ax.legend(); guardar(fig, 'dw_calidad_tau'); plt.show()
    fig, ejes = plt.subplots(1, 3, figsize=(ANCHO_2COL, 2.7), constrained_layout=True, sharey=True)
    for ax, isla, nombre in zip(ejes, ISLAS, NOMBRES):
        ax.set_title(nombre)
        if isla in histogramas:
            for clase, hist in enumerate(histogramas[isla]):
                if sum(hist): ax.plot(np.linspace(.025, .975, 20), hist, label=CLASES[clase])
        ax.set(xlabel='Normalized vote entropy', ylabel='Pixels (count)', yscale='symlog')
    handles, labels = next(((ax.get_legend_handles_labels()) for ax in ejes if ax.lines), ([], []))
    if handles: fig.legend(handles, labels, loc='outside lower center', ncol=3)
    guardar(fig, 'dw_calidad_entropia'); plt.show()


def limpieza():
    usar_estilo_ieee()
    datos = {}
    for isla in ISLAS:
        rutas = sorted((RAIZ / 'data/processed/dw_limpio').glob(f'{isla}_*.npz'))
        if not rutas:
            continue
        ruta = rutas[-1]
        anio = ruta.stem.rsplit('_', 1)[-1]
        cubo_ruta = RAIZ / 'data/processed/dw_cubo' / f'{isla}_{anio}.npz'
        metrica_ruta = RAIZ / 'results/metrics' / f'dw_limpieza_{isla}_{anio}.json'
        if not cubo_ruta.exists() or not metrica_ruta.exists():
            continue
        with np.load(ruta) as limpio, np.load(cubo_ruta) as cubo:
            despues = limpio['etiquetas3']; valido = despues > 0
            antes = np.where(valido, a_tres_clases(moda_anual(cubo['conteos'])), 0)
            confianza = limpio['confianza'][valido]
            metricas = json.loads(metrica_ruta.read_text())
            datos[isla] = dict(anio=anio, antes=antes, despues=despues, confianza=confianza, metricas=metricas)
    if not datos:
        print('No cleaned cubes are available: local elevation and slope are required.')
        return
    resumen = {}
    for isla, d in datos.items():
        hist, bordes = np.histogram(d['confianza'][np.isfinite(d['confianza'])], bins=20, range=(0, 1))
        resumen[isla] = {'year': d['anio'], 'before': [int((d['antes'] == c).sum()) for c in (1, 2, 3)],
                         'after': [int((d['despues'] == c).sum()) for c in (1, 2, 3)],
                         'confidence_histogram': hist.tolist(), 'confidence_edges': bordes.tolist(), **d['metricas']}
    _guardar_metricas('figuras_limpieza', resumen)
    isla = next(iter(datos)); d = datos[isla]
    from scipy.ndimage import uniform_filter
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    diferencia = (d['antes'] != d['despues']) & (d['antes'] > 0) & (d['despues'] > 0)
    posiciones = np.argwhere(d['despues'] > 0)
    if diferencia.any():
        densidad = uniform_filter(diferencia.astype('float32'), size=200)
        centro = np.unravel_index(np.argmax(densidad), densidad.shape)
    elif posiciones.size:
        centro = np.median(posiciones, axis=0).astype(int)
    else:
        centro = np.array(d['antes'].shape) // 2
    limites = tuple(slice(max(0, c - 100), min(s, c + 100)) for c, s in zip(centro, d['antes'].shape))
    colores = ['#9b6d46', '#548158', '#457396']
    cmap = ListedColormap(colores)
    norma = BoundaryNorm([.5, 1.5, 2.5, 3.5], 3)
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_2COL, 3), constrained_layout=True)
    for ax, imagen, titulo in zip(ejes, (d['antes'], d['despues']), ('Before', 'After')):
        ax.imshow(np.ma.masked_equal(imagen[limites], 0), cmap=cmap, norm=norma, interpolation='nearest')
        ax.set(xlabel='Column (30 m)', ylabel='Row (30 m)', title=titulo)
    fig.legend(handles=[Patch(color=color, label=nombre) for color, nombre in zip(colores, ('Bare / rock', 'Vegetation', 'Water'))], loc='outside lower center', ncol=3)
    guardar(fig, 'dw_limpieza_mapa'); plt.show()
    reglas = ('pendiente', 'fernandina', 'agua_elevada', 'nieve'); etiquetas = ('Slope', 'Fernandina', 'High water', 'Snow')
    fig, ax = plt.subplots(figsize=(ANCHO_2COL, 3), constrained_layout=True)
    for indice, (isla, d) in enumerate(datos.items()):
        ax.bar(np.arange(4) + indice * .25, [d['metricas'][r] for r in reglas], width=.25, label=NOMBRES[ISLAS.index(isla)])
    ax.set_xticks(np.arange(4) + .25, etiquetas); ax.set_ylabel('Pixels affected (count)'); ax.legend(); guardar(fig, 'dw_limpieza_reglas'); plt.show()
    fig, ejes = plt.subplots(1, len(datos), figsize=(ANCHO_2COL, 2.7), squeeze=False, constrained_layout=True)
    for ax, (isla, d) in zip(ejes[0], datos.items()):
        ax.bar(np.arange(3)-.2, resumen[isla]['before'], .4, label='Before'); ax.bar(np.arange(3)+.2, resumen[isla]['after'], .4, label='After')
        ax.set_xticks(range(3), ['Bare', 'Vegetation', 'Water'], rotation=30); ax.set(title=NOMBRES[ISLAS.index(isla)], ylabel='Pixels (count)')
    handles, etiquetas = ejes[0, 0].get_legend_handles_labels()
    fig.legend(handles, etiquetas, loc='outside lower center', ncol=2)
    guardar(fig, 'dw_limpieza_composicion'); plt.show()
    fig, ax = plt.subplots(figsize=(ANCHO_2COL / 2, 2.5), constrained_layout=True)
    for isla, d in datos.items():
        ax.stairs(resumen[isla]['confidence_histogram'], resumen[isla]['confidence_edges'], label=NOMBRES[ISLAS.index(isla)])
        for umbral in d['metricas']['umbrales'].values(): ax.axvline(1-umbral, alpha=.25, linestyle='--')
    ax.set(xlabel='Confidence (1 − entropy)', ylabel='Pixels (count)', yscale='symlog'); ax.legend(); guardar(fig, 'dw_limpieza_confianza'); plt.show()
