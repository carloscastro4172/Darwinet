"""Dynamic World figures for San Cristóbal (presentation). Current data, before the plan 47 corrections.

Output: folder given as argument (default ~/Downloads/Darwinet_presentacion_DynamicWorld/figuras).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

RAIZ = Path(__file__).resolve().parents[2]
ANIOS = [2016, 2017, 2018, 2019, 2020, 2022]
CLASES_DW = ['Water', 'Trees', 'Grass', 'Flooded veg.', 'Crops', 'Shrub', 'Built', 'Bare soil', 'Snow/ice']
COLOR_LEYENDA = {1: '#8C6D31', 2: '#009E73', 3: '#0072B2'}
NOMBRE_LEYENDA = {1: 'Bare soil and rock', 2: 'Vegetation', 3: 'Water'}


def observaciones_por_clase():
    total = np.zeros((2, 9), dtype=np.int64)
    for anio in ANIOS:
        for ruta in sorted((RAIZ / f'data/interim/entrenamiento_conteos/{anio}').glob('bloque_*.npz')):
            total += np.load(ruta)['conteos'].sum(axis=(2, 3), dtype=np.int64)
    return total


def cobertura_por_anio():
    filas = {}
    for anio in ANIOS:
        validos, px = 0, 0
        for ruta in sorted((RAIZ / f'data/interim/entrenamiento/entrenamiento/{anio}').glob('bloque_*.npz')):
            e = np.load(ruta)['etiquetas']
            ok = (e[0] > 0) & (e[0] == e[1])
            validos += int(ok.sum())
            px += ok.size
        filas[anio] = validos / px
    return filas


def bloque_ejemplo():
    mejor, mejor_frac = None, -1.0
    for ruta in sorted((RAIZ / 'data/interim/entrenamiento/entrenamiento/2016').glob('bloque_*.npz')):
        e = np.load(ruta)['etiquetas']
        frac = float(((e[0] > 0) & (e[0] == e[1])).mean())
        if frac > mejor_frac:
            mejor, mejor_frac = ruta, frac
    d = np.load(mejor)
    return mejor.name, d['entradas'], d['etiquetas'], mejor_frac


def rgb_calida(entradas):
    rgb = np.stack([entradas[0, 2], entradas[0, 1], entradas[0, 0]], axis=-1)
    lo, hi = np.nanpercentile(rgb, 2), np.nanpercentile(rgb, 98)
    rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)
    return np.where(np.isfinite(rgb), rgb, 1.0)


def main(salida):
    salida.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 14, 'axes.spines.top': False, 'axes.spines.right': False})

    obs = observaciones_por_clase()
    cuota = obs / obs.sum(axis=1, keepdims=True)
    x = np.arange(len(CLASES_DW))
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - 0.2, cuota[0] * 100, 0.4, label='Warm season (Feb–May)', color='#D55E00')
    ax.bar(x + 0.2, cuota[1] * 100, 0.4, label='Wet season (Jun–Dec)', color='#56B4E9')
    ax.set_xticks(x, CLASES_DW, rotation=30, ha='right')
    ax.set_ylabel('Valid observations (%)')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(salida / 'dw_9_clases_sc.png', dpi=200)
    plt.close(fig)

    cob = cobertura_por_anio()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([str(a) for a in cob], [v * 100 for v in cob.values()], color='#0072B2')
    for i, v in enumerate(cob.values()):
        ax.text(i, v * 100 + 0.4, f'{v * 100:.1f}%', ha='center')
    ax.set_ylabel('Pixels with a valid label (%)')
    ax.set_xlabel('Year')
    ax.set_ylim(0, max(cob.values()) * 100 + 5)
    fig.tight_layout()
    fig.savefig(salida / 'cobertura_etiquetas_por_anio.png', dpi=200)
    plt.close(fig)

    nombre, entradas, etiquetas, frac = bloque_ejemplo()
    ok = (etiquetas[0] > 0) & (etiquetas[0] == etiquetas[1])
    mapa = np.where(ok, etiquetas[0], 0)
    cmap = ListedColormap(['#FFFFFF', COLOR_LEYENDA[1], COLOR_LEYENDA[2], COLOR_LEYENDA[3]])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 6))
    a.imshow(rgb_calida(entradas))
    a.set_title('Landsat, warm season (RGB)')
    b.imshow(mapa, cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
    b.set_title('Dynamic World label (3 classes)')
    for ax_ in (a, b):
        ax_.set_xticks([])
        ax_.set_yticks([])
    handles = [Patch(color=COLOR_LEYENDA[k], label=NOMBRE_LEYENDA[k]) for k in (2, 1, 3)]
    handles.append(Patch(facecolor='#FFFFFF', edgecolor='#999999', label='No valid label'))
    b.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(salida / 'bloque_ejemplo_sc.png', dpi=200)
    plt.close(fig)

    print('bloque_ejemplo', nombre, round(frac, 3))
    print('cobertura', {a: round(v, 4) for a, v in cob.items()})
    print('cuota cálida', dict(zip(CLASES_DW, np.round(cuota[0], 4))))


if __name__ == '__main__':
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'Downloads/Darwinet_presentacion_DynamicWorld/figuras'
    main(destino)
