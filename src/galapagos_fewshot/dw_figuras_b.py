"""Figuras IEEE de transferencia, sensibilidad y gradiente a partir de métricas."""
import json

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from .dw_cubo import RAIZ
from .ieee_plots import ANCHO_2COL, guardar, usar_estilo_ieee


def _leer(nombre):
    return json.loads((RAIZ / 'results/metrics' / nombre).read_text())


def _resultados(isla, patron):
    return [_leer(f'dw_transferencia_{isla}_{patron}_{s}.json') for s in range(5)]


def _resumen(resultados):
    medias = np.array([r['f1_macro'] for r in resultados])
    limites = np.array([r['intervalos_95']['f1_macro'] for r in resultados])
    return medias.mean(), limites.mean(axis=0)


def figuras_transferencia():
    usar_estilo_ieee()
    islas = [('isabela', 'Isabela'), ('fernandina', 'Fernandina')]
    nombres = [('dw_crudo', 'Raw DW'), ('crudo_ce', 'Raw + CE'), ('limpio_ce', 'Clean + CE'),
               ('limpio_sce', 'Clean + SCE'), ('xgboost', 'XGBoost')]
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_2COL, 2.7), sharey=True)
    for ax, (isla, titulo) in zip(ejes, islas):
        for i, (nombre, etiqueta) in enumerate(nombres):
            r = [_leer(f'dw_transferencia_{isla}_dw_crudo.json')] if nombre == 'dw_crudo' else _resultados(isla, nombre)
            media, (bajo, alto) = _resumen(r)
            ax.bar(i, media, color=f'C{i}', label=etiqueta)
            ax.vlines(i, bajo, alto, color='black', linewidth=1)
        ax.set_title(titulo); ax.set_xticks(range(len(nombres)), [x[1] for x in nombres], rotation=40, ha='right')
        ax.set_ylim(0, 1); ax.set_ylabel('Macro F1')
    fig.text(.5, -.12, 'Bars: mean across seeds; lines: mean of model-specific 95% block-bootstrap intervals.', ha='center', fontsize=7)
    guardar(fig, 'dw_transferencia_comparacion'); plt.close(fig)

    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_2COL, 2.4), sharey=True)
    escenarios = [('limpio_sce', '0'), ('tta', 'TTA')] + [(f'few_shot_{k}', str(k)) for k in (10, 20, 50, 100)]
    for ax, (isla, titulo) in zip(ejes, islas):
        resumen = [_resumen(_resultados(isla, nombre)) for nombre, _ in escenarios]
        media = np.array([x[0] for x in resumen]); limites = np.array([x[1] for x in resumen])
        ax.plot(range(len(media)), media, marker='o'); ax.fill_between(range(len(media)), limites[:, 0], limites[:, 1], alpha=.2)
        ax.set_xticks(range(len(media)), [x[1] for x in escenarios]); ax.set_title(titulo)
        ax.set_xlabel('Adaptation samples per class'); ax.set_ylabel('Macro F1'); ax.set_ylim(0, 1)
    fig.text(.5, -.04, 'Bands: mean of model-specific 95% block-bootstrap intervals.', ha='center', fontsize=7)
    guardar(fig, 'dw_transferencia_fewshot'); plt.close(fig)

    fig, ejes = plt.subplots(2, 2, figsize=(ANCHO_2COL, 5.4))
    fig.subplots_adjust(hspace=.65, bottom=.18)
    for fila, (isla, titulo) in enumerate(islas):
        mejor = 'few_shot_100'
        for columna, nombre in enumerate(('limpio_sce', mejor)):
            matrices = np.array([r['matriz_confusion'] for r in _resultados(isla, nombre)], dtype=float).sum(axis=0)
            normalizada = np.divide(matrices, matrices.sum(axis=1, keepdims=True), out=np.zeros_like(matrices), where=matrices.sum(axis=1, keepdims=True) > 0)
            ax = ejes[fila, columna]; ax.imshow(normalizada, vmin=0, vmax=1, cmap='Blues')
            ax.set_xticks(range(3), ['Rock', 'Vegetation', 'Water'], rotation=35, ha='right')
            ax.set_yticks(range(3), ['Rock', 'Vegetation', 'Water'])
            etiqueta = 'Zero-shot' if nombre == 'limpio_sce' else ('TTA' if nombre == 'tta' else f"Few-shot k={nombre.rsplit('_', 1)[-1]}")
            ax.set_title(f'{titulo}: {etiqueta}')
            for y in range(3):
                for x in range(3): ax.text(x, y, f'{normalizada[y, x]:.2f}', ha='center', va='center', color='white' if normalizada[y, x] > .5 else 'black')
    fig.text(.5, .02, 'Adaptation scenario fixed in advance; no selection on evaluation data.', ha='center', fontsize=7)
    guardar(fig, 'dw_transferencia_confusion'); plt.close(fig)

    with np.load(RAIZ / 'results/metrics/dw_fernandina_mapas.npz') as mapas:
        fig, ejes = plt.subplots(1, 4, figsize=(ANCHO_2COL, 2.1))
        cmap = ListedColormap(['white', '#a87d48', '#49804a', '#4573a7'])
        for ax, (clave, titulo) in zip(ejes, [('reference', 'Reference'), ('raw_dw', 'Raw DW'), ('zero_shot', 'Zero-shot'), ('adapted', 'Adapted')]):
            datos = mapas[clave]; alto, ancho = datos.shape
            ax.imshow(datos[alto//4:3*alto//4, ancho//4:3*ancho//4], cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
            ax.set_title(titulo); ax.axis('off')
        fig.legend(handles=[Patch(facecolor=c, label=n) for c, n in
                            [('#a87d48', 'Rock'), ('#49804a', 'Vegetation'), ('#4573a7', 'Water')]],
                   loc='lower center', ncol=3, frameon=False)
        guardar(fig, 'dw_transferencia_mapas'); plt.close(fig)


def figuras_sensibilidad_gradiente():
    usar_estilo_ieee()
    islas = [('isabela', 'Isabela'), ('fernandina', 'Fernandina')]
    taus = [30, 40, 50, 60, 70, 80, 90]
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_2COL, 2.4))
    for isla, titulo in islas:
        grupos = [[_leer(f'dw_tau_{isla}_{t}_{s}.json') for s in range(3)] for t in taus]
        ejes[0].plot(taus, [np.mean([v['f1_macro'] for v in g]) for g in grupos], marker='o', label=titulo)
        ejes[1].plot(taus, [np.mean([v['cobertura_entrenamiento'] for v in g]) for g in grupos], marker='o', label=titulo)
    for ax, ylabel in zip(ejes, ['Macro F1', 'Training label coverage']):
        ax.set_xlabel('Temporal threshold (%)'); ax.set_ylabel(ylabel); ax.legend()
    guardar(fig, 'dw_tau_sensibilidad'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(ANCHO_2COL, 2.4))
    posiciones = np.arange(4); ancho = .35
    for i, clave in enumerate(('cobertura_dw_crudo', 'cobertura_estudiante')):
        valores = []
        for isla, _ in islas:
            r = _leer(f'dw_tau_{isla}_50_0.json')
            valores += [r['estratos'][estrato][clave] if r['estratos'][estrato] else np.nan for estrato in ('bajo', 'alto')]
        ax.bar(posiciones + (i-.5)*ancho, valores, ancho, label=('Raw DW' if i == 0 else 'Student'))
    ax.set_xticks(posiciones, ['Isabela low', 'Isabela high', 'Fernandina low', 'Fernandina high'])
    ax.set_ylabel('Coverage'); ax.legend(); ax.set_ylim(0, 1.1)
    guardar(fig, 'dw_tau_cobertura'); plt.close(fig)
    grad = [_leer(f'dw_gradiente_{isla}.json') for isla in ('san_cristobal', 'isabela', 'fernandina')]
    fig, ax = plt.subplots(figsize=(ANCHO_2COL, 2.4))
    for i, (metodo, nombre) in enumerate((('dw_crudo', 'Raw DW'), ('estudiante', 'Student'))):
        ax.bar(np.arange(3)+(i-.5)*.35, [r['comparacion'][metodo]['f1_macro'] for r in grad], .35, label=nombre)
    ax.set_xticks(range(3), ['San Cristóbal', 'Isabela', 'Fernandina']); ax.set_ylabel('Macro F1'); ax.legend()
    guardar(fig, 'dw_gradiente_f1'); plt.close(fig)
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_2COL, 2.4))
    for r in grad:
        nombre = {'san_cristobal': 'San Cristóbal', 'isabela': 'Isabela', 'fernandina': 'Fernandina'}[r['isla']]
        ejes[0].plot(range(4), [v['entropia_media'] for v in r['entropia_por_elevacion']], marker='o', label=nombre)
        ejes[1].plot(range(3), [v['entropia_media'] for v in r['entropia_por_clase']], marker='o', label=nombre)
    ejes[0].set_xticks(range(4), ['0–100', '100–300', '300–600', '>600']); ejes[0].set_xlabel('Elevation (m)')
    ejes[1].set_xticks(range(3), ['Rock', 'Vegetation', 'Water']); ejes[1].set_xlabel('Predicted class')
    if all(r['entropia_por_clase'][2]['n'] == 0 for r in grad):
        ejes[1].text(.98, .04, 'No water predictions', transform=ejes[1].transAxes, ha='right', fontsize=7)
    for ax in ejes: ax.set_ylabel('Normalized predictive entropy'); ax.legend()
    guardar(fig, 'dw_gradiente_entropia'); plt.close(fig)
    with np.load(RAIZ / 'results/metrics/dw_gradiente_fernandina_mapa.npz') as mapas:
        fig, ax = plt.subplots(figsize=(3.5, 3)); im = ax.imshow(mapas['entropia'], cmap='viridis', vmin=0, vmax=1)
        ax.axis('off'); fig.colorbar(im, ax=ax, label='Normalized predictive entropy')
        guardar(fig, 'dw_gradiente_mapa'); plt.close(fig)
