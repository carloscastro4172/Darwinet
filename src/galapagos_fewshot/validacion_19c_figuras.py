"""Figuras de soporte del piloto ciego 19C.1."""
import json
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def figura_soporte(preflight, seleccion, maestro, destino):
    """Compara marco elegible con cuota directa y selección por estrato/isla."""
    preflight = json.loads(Path(preflight).read_text(encoding='utf-8'))
    seleccion = json.loads(Path(seleccion).read_text(encoding='utf-8'))
    with Path(maestro).open(encoding='utf-8', newline='') as archivo:
        filas = list(csv.DictReader(archivo))
    islas = ('san_cristobal', 'isabela', 'fernandina')
    estratos = ('built_directo', 'built_omision_dw', 'crops_directo', 'crops_omision_dw',
                'trees', 'grass', 'shrub_and_scrub', 'ambiguo', 'residual')
    etiquetas = ('built · directo', 'built · omisión DW', 'crops · directo', 'crops · omisión DW',
                 'trees', 'grass', 'shrub_and_scrub', 'ambiguo', 'residual')
    fig, ejes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, constrained_layout=True)
    colores = plt.get_cmap('tab10').colors
    for ax, isla in zip(ejes, islas):
        marco = preflight['islas'][isla]
        muestra = seleccion['islas'][isla]
        n = np.asarray([marco['N_por_estrato'].get(h, 0) for h in estratos], dtype=float)
        q = np.asarray([marco['q_directo_por_estrato'].get(h, 0) for h in estratos], dtype=float)
        n_sel = np.asarray([sum(f['isla'] == isla and f['estrato'] == h for f in filas)
                            for h in estratos], dtype=float)
        x = np.arange(len(estratos))
        ax.bar(x, np.maximum(n, 1), color=colores[:len(x)], alpha=.24, label='N elegible (eje log)')
        ax.scatter(x, np.maximum(q, .7), marker='s', color='black', s=24, label='q directo')
        ax.scatter(x, np.maximum(n_sel, .7), marker='o', facecolors='white', edgecolors='black', s=38,
                   label='n seleccionado')
        ax.set_yscale('log')
        ax.set_ylabel('Celdas · log')
        ax.set_title(f"{isla.replace('_', ' ').title()} · n={muestra['n_seleccionado']} / 30")
        ax.grid(axis='y', alpha=.2)
    ejes[-1].set_xticks(np.arange(len(estratos)), etiquetas, rotation=25, ha='right')
    ejes[0].legend(ncol=3, loc='upper right', fontsize=8)
    fig.suptitle('Marco y soporte del piloto enriquecido 19C.1\nN elegible, cupo directo q y muestra final n; no es estimador insular')
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino.with_suffix('.png'), dpi=220)
    fig.savefig(destino.with_suffix('.pdf'))
    plt.close(fig)
    return [str(destino.with_suffix(ext)) for ext in ('.png', '.pdf')]
