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


def figuras_nueve_transferencia():
    """Muestra resultados DW de nueve clases sin usar la referencia como verdad de terreno."""
    import yaml
    from .dw_mensual import _clases
    usar_estilo_ieee()
    clases = _clases()
    colores = ['#419bdf', '#397d49', '#88b053', '#7a87c6', '#e49635',
               '#dfc35a', '#c4281b', '#a59b8f', '#b39fe1']
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    islas = ('san_cristobal', 'isabela', 'fernandina')
    fig, ejes = plt.subplots(1, len(islas), figsize=(ANCHO_2COL, 3.5), sharey=True)
    for ax, isla in zip(ejes, islas):
        r = (_leer(f'dw_gradiente_{isla}_9c.json')['comparacion']['estudiante_dw_limpio_9c']
             if isla == 'san_cristobal' else _leer(f'dw_transferencia_{isla}_limpio_sce_0_9c.json')['dw_limpio_9c'])
        f1 = np.array([np.nan if v is None else v for v in r['f1_por_clase']])
        ax.bar(range(len(clases)), f1, color=colores)
        for i, (v, ic, soporte) in enumerate(zip(f1, r['intervalos_95']['f1_por_clase'], r['soporte'])):
            if ic is not None:
                ax.vlines(i, ic[0], ic[1], color='black', lw=.8)
            ax.text(i, 0.02, str(soporte), rotation=90, fontsize=5, ha='center')
        ax.set_xticks(range(len(clases)), clases, rotation=75, ha='right')
        ax.set_title(isla.title()); ax.set_ylim(0, 1); ax.set_ylabel('F1 vs clean DW (not ground truth)')
    guardar(fig, 'dw_f1_clases_9c'); plt.close(fig)

    fig, ejes = plt.subplots(len(islas), 3, figsize=(ANCHO_2COL, 8.5))
    for fila, isla in enumerate(islas):
        if isla == 'san_cristobal':
            comparacion = _leer(f'dw_gradiente_{isla}_9c.json')['comparacion']
            raw, student = comparacion['dw_crudo_limpio_9c'], comparacion['estudiante_dw_limpio_9c']
        else:
            raw = _leer(f'dw_transferencia_{isla}_dw_crudo_9c.json')['dw_limpio_9c']
            student = _leer(f'dw_transferencia_{isla}_limpio_sce_0_9c.json')['dw_limpio_9c']
        matrices = (np.asarray(raw['confusion']), np.diag(raw['soporte']), np.asarray(student['confusion']))
        for ax, matriz, titulo in zip(ejes[fila], matrices, ('Raw DW', 'Clean DW', 'Student')):
            suma = matriz.sum(axis=1, keepdims=True)
            normal = np.divide(matriz, suma, out=np.zeros_like(matriz, dtype=float), where=suma > 0)
            normal = np.ma.masked_where(np.broadcast_to(suma == 0, normal.shape), normal)
            cmap = plt.get_cmap('Blues').copy(); cmap.set_bad('#bbbbbb')
            ax.imshow(normal, vmin=0, vmax=1, cmap=cmap)
            ax.set_xticks(range(len(clases)), clases, rotation=90, fontsize=5)
            ax.set_yticks(range(len(clases)), clases, fontsize=5)
            ax.set_title(f'{isla.title()} — {titulo}')
    fig.text(.5, .01, 'Rows: clean DW; grey: no reference support. DW is not ground truth.', ha='center', fontsize=6)
    fig.tight_layout(rect=(0, .03, 1, 1)); guardar(fig, 'dw_matrices_9c'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(ANCHO_2COL, 2.7))
    posiciones, etiquetas = [], []
    for j, isla in enumerate(islas):
        if isla == 'san_cristobal':
            comparacion = _leer(f'dw_gradiente_{isla}_9c.json')['comparacion']
            raw, student = comparacion['dw_crudo_limpio_9c'], comparacion['estudiante_dw_limpio_9c']
        else:
            raw = _leer(f'dw_transferencia_{isla}_dw_crudo_9c.json')['dw_limpio_9c']
            student = _leer(f'dw_transferencia_{isla}_limpio_sce_0_9c.json')['dw_limpio_9c']
        cantidades = [np.asarray(raw['confusion']).sum(axis=0), np.asarray(raw['soporte']), np.asarray(student['confusion']).sum(axis=0)]
        for k, (nombre, valores) in enumerate(zip(('Raw', 'Clean', 'Student'), cantidades)):
            x = j * 4 + k; posiciones.append(x); etiquetas.append(f'{isla.title()}\n{nombre}')
            inferior = 0.
            for c, valor in enumerate(valores / valores.sum()):
                ax.bar(x, valor, bottom=inferior, color=colores[c]); inferior += valor
    ax.set_xticks(posiciones, etiquetas); ax.set_ylabel('Fraction on clean DW footprint')
    fig.legend(handles=[Patch(facecolor=c, label=n) for c, n in zip(colores, clases)], loc='lower center', ncol=3, fontsize=6)
    fig.subplots_adjust(bottom=.37); guardar(fig, 'dw_composicion_9c'); plt.close(fig)

    with np.load(RAIZ / 'results/metrics/dw_fernandina_mapas_9c.npz') as mapas:
        cmap = ListedColormap(colores); cmap.set_bad('lightgrey')
        fig, ejes = plt.subplots(1, 4, figsize=(ANCHO_2COL, 2.8))
        for ax, (clave, titulo) in zip(ejes, (('raw_dw_9c', 'Raw DW'), ('clean_dw_9c', 'Clean DW'), ('zero_shot_9c', 'Zero-shot'), ('adapted_9c', 'Few-shot'))):
            a = mapas[clave]; h, w = a.shape
            ax.imshow(np.ma.masked_equal(a[h//4:3*h//4, w//4:3*w//4], 255), cmap=cmap, vmin=-.5, vmax=len(clases)-.5, interpolation='nearest')
            ax.set_title(titulo); ax.axis('off')
        fig.legend(handles=[Patch(facecolor=c, label=n) for c, n in zip(colores, clases)], loc='lower center', ncol=3, fontsize=6)
        guardar(fig, 'dw_mapas_9c'); plt.close(fig)

    filas = []
    for isla in ('isabela', 'fernandina'):
        for metodo in ('crudo_ce', 'limpio_ce', 'limpio_sce', 'xgboost'):
            for semilla in cfg['estudiante']['semillas']:
                v2 = _leer(f'dw_transferencia_{isla}_{metodo}_{semilla}.json')['f1_macro']
                v3 = _leer(f'dw_transferencia_{isla}_{metodo}_{semilla}_9c.json')['f1_macro']
                filas.append((isla, metodo, semilla, v2, v3))
    import csv
    with (RAIZ / 'results/metrics/dw_comparacion_v2_v3_9c.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['island', 'method', 'seed', 'v2_macro_f1', 'v3_aggregated_macro_f1']); writer.writerows(filas)

    # The reference is three-class; use only aggregated model predictions here.
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_2COL, 3), sharey=True)
    metodos = ('dw_crudo', 'crudo_ce', 'limpio_ce', 'limpio_sce', 'xgboost')
    for ax, isla in zip(ejes, ('isabela', 'fernandina')):
        for pos, metodo in enumerate(metodos):
            resultados = ([_leer(f'dw_transferencia_{isla}_dw_crudo_9c.json')] if metodo == 'dw_crudo' else
                          [_leer(f'dw_transferencia_{isla}_{metodo}_{semilla}_9c.json') for semilla in cfg['estudiante']['semillas']])
            media, (bajo, alto) = _resumen(resultados)
            ax.bar(pos, media, color=f'C{pos}'); ax.vlines(pos, bajo, alto, color='black')
        ax.set_title(isla.title()); ax.set_ylim(0, 1); ax.set_ylabel('Aggregated 3-class macro F1')
        ax.set_xticks(range(len(metodos)), ('Raw DW', 'Raw CE', 'Clean CE', 'Clean SCE', 'XGBoost'), rotation=45, ha='right')
    fig.tight_layout(); guardar(fig, 'dw_transferencia_comparacion_9c'); plt.close(fig)

    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_2COL, 2.5), sharey=True)
    escenarios = [('limpio_sce', '0'), ('tta', 'TTA')] + [(f'few_shot_{k}', str(k)) for k in cfg['transferencia']['few_shot']['k']]
    for ax, isla in zip(ejes, ('isabela', 'fernandina')):
        resumen = [_resumen([_leer(f'dw_transferencia_{isla}_{nombre}_{semilla}_9c.json') for semilla in cfg['estudiante']['semillas']]) for nombre, _ in escenarios]
        media = np.array([v[0] for v in resumen]); limites = np.array([v[1] for v in resumen])
        ax.plot(range(len(media)), media, marker='o'); ax.fill_between(range(len(media)), limites[:, 0], limites[:, 1], alpha=.2)
        ax.set_xticks(range(len(media)), [v[1] for v in escenarios]); ax.set_title(isla.title())
        ax.set_xlabel('Adaptation samples per class'); ax.set_ylabel('Aggregated 3-class macro F1'); ax.set_ylim(0, 1)
    fig.tight_layout(); guardar(fig, 'dw_transferencia_fewshot_9c'); plt.close(fig)

    fig, ejes = plt.subplots(2, 2, figsize=(ANCHO_2COL, 5))
    k = max(cfg['transferencia']['few_shot']['k'])
    for fila, isla in enumerate(('isabela', 'fernandina')):
        for col, nombre in enumerate(('limpio_sce', f'few_shot_{k}')):
            matriz = sum(np.asarray(_leer(f'dw_transferencia_{isla}_{nombre}_{semilla}_9c.json')['matriz_confusion']) for semilla in cfg['estudiante']['semillas'])
            suma = matriz.sum(axis=1, keepdims=True)
            valores = np.divide(matriz, suma, out=np.zeros_like(matriz, dtype=float), where=suma > 0)
            ax = ejes[fila, col]; ax.imshow(valores, vmin=0, vmax=1, cmap='Blues')
            ax.set_xticks(range(3), ['Rock', 'Vegetation', 'Water'], rotation=45, ha='right')
            ax.set_yticks(range(3), ['Rock', 'Vegetation', 'Water'])
            ax.set_title(f'{isla.title()} — {"Zero-shot" if col == 0 else "Few-shot"}')
    fig.tight_layout(); guardar(fig, 'dw_transferencia_confusion_9c'); plt.close(fig)

    with np.load(RAIZ / 'results/metrics/dw_fernandina_mapas_9c.npz') as mapas:
        fig, ejes = plt.subplots(1, 4, figsize=(ANCHO_2COL, 2.1))
        cmap = ListedColormap(['white', '#a87d48', '#49804a', '#4573a7'])
        for ax, (clave, titulo) in zip(ejes, [('reference', 'Reference'), ('raw_dw', 'Raw DW'), ('zero_shot', 'Zero-shot'), ('adapted', 'Adapted')]):
            datos = mapas[clave]; alto, ancho = datos.shape
            ax.imshow(datos[alto//4:3*alto//4, ancho//4:3*ancho//4], cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
            ax.set_title(titulo); ax.axis('off')
        fig.legend(handles=[Patch(facecolor=c, label=n) for c, n in [('#a87d48', 'Rock'), ('#49804a', 'Vegetation'), ('#4573a7', 'Water')]], loc='lower center', ncol=3)
        guardar(fig, 'dw_transferencia_mapas_9c'); plt.close(fig)


def figuras_nueve_sensibilidad():
    import yaml
    from .dw_mensual import _clases
    usar_estilo_ieee()
    clases = _clases()
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    islas = ('isabela', 'fernandina')
    taus = cfg['escalera_tau']
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_2COL, 2.8))
    for isla in islas:
        grupos = [[_leer(f'dw_tau_{isla}_{int(round(t * 100))}_{s}_9c.json') for s in cfg['estudiante']['semillas'][:3]] for t in taus]
        ejes[0].plot(taus, [np.mean([r['dw_crudo_9c']['f1_macro'] for r in g]) for g in grupos], marker='o', label=isla.title())
        ejes[1].plot(taus, [np.mean([r['cobertura_entrenamiento'] for r in g]) for g in grupos], marker='o', label=isla.title())
    for ax, etiqueta in zip(ejes, ('Macro F1 vs raw DW', 'Training label coverage')):
        ax.set_xlabel('Temporal threshold τ'); ax.set_ylabel(etiqueta); ax.legend()
    guardar(fig, 'dw_tau_sensibilidad_9c'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(ANCHO_2COL, 3.2))
    for isla in ('san_cristobal', *islas):
        r = _leer(f'dw_gradiente_{isla}_9c.json')
        ax.plot(range(len(clases)), [v['entropia_media'] if v['entropia_media'] is not None else np.nan for v in r['entropia_por_clase']], marker='o', label=isla.replace('_', ' ').title())
    ax.set_xticks(range(len(clases)), clases, rotation=70, ha='right')
    ax.set_ylabel('Normalized predictive entropy'); ax.set_xlabel('Predicted DW class'); ax.legend()
    fig.tight_layout(); guardar(fig, 'dw_gradiente_entropia_9c'); plt.close(fig)
