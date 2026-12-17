"""Figures for the nine-class audit, generated from audit tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from .dw_auditoria import RAIZ, _clases

METRICAS = RAIZ / 'results/metrics'
FIGURAS = RAIZ / 'results/figures'
COLORES = dict(zip(_clases(), plt.get_cmap('tab10').colors))
ISLAS = ('san_cristobal', 'isabela', 'fernandina')


def _guardar(fig, nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGURAS / f'auditoria_9c_{nombre}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def _anios_entrenamiento():
    import yaml
    return yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())['anios']['entrenamiento']


ETAPAS = {'moda_30m': '30 m mode', 'tau': 'Temporal coverage', 'bloques_grupo': 'Spatial blocks',
          'entropia': 'Vote entropy', 'reglas_fisicas': 'Physical rules',
          'muestreo_px_por_anio': 'Annual subsampling', 'estudiante_entrenamiento': 'Student inputs'}


def figura_embudo(clases=('built',)):
    datos = pd.read_csv(METRICAS / 'auditoria_9c_embudo.csv')
    datos = datos[~datos.exploratorio & datos.clase.isin(clases)]
    fig, axes = plt.subplots(len(clases), 3, figsize=(13, 3.5*len(clases)), squeeze=False, sharex=True)
    for fila, clase in enumerate(clases):
        for col, isla in enumerate(ISLAS):
            ax = axes[fila, col]
            d = datos[(datos.clase == clase) & (datos.isla == isla)]
            d = d[d.grupo == ('entrenamiento' if isla == 'san_cristobal' else 'adaptacion')]
            if isla == 'san_cristobal':
                d = d[d.anio.isin(_anios_entrenamiento())]
            etapas = [e for e in ETAPAS if e in set(d.etapa)]
            matriz = d.pivot(index='anio', columns='etapa', values='n').reindex(columns=etapas)
            y = np.arange(len(etapas))
            for _, valores in matriz.iterrows():
                ax.plot(valores.clip(lower=1), y, color='0.75', linewidth=.55, zorder=1)
            mediana, minimo, maximo = matriz.median(), matriz.min(), matriz.max()
            ax.hlines(y, minimo.clip(lower=1), maximo.clip(lower=1), color=COLORES[clase], alpha=.45, linewidth=3)
            ax.plot(mediana.clip(lower=1), y, 'o-', color=COLORES[clase], label='Median (range: min–max)', zorder=2)
            ax.set_yticks(y, [ETAPAS[e] for e in etapas], fontsize=7); ax.invert_yaxis()
            ax.set_xscale('log'); ax.set_title(f"{isla.replace('_', ' ').title()}: {clase}")
            ax.set_xlabel('Pixels (zero displayed at 1)'); ax.grid(axis='x', alpha=.2)
            ax.legend(fontsize=6, loc='upper left', bbox_to_anchor=(0, -.35))
    fig.suptitle('Agreement with Dynamic World — support funnel')
    _guardar(fig, 'embudo_built' if clases == ('built',) else 'embudo_clases')


def figura_distribucion():
    datos = pd.read_csv(METRICAS / 'auditoria_9c_distribucion.csv')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, isla in zip(axes, ISLAS):
        d = datos[(datos.isla == isla) & (datos.anio == datos[datos.isla == isla].anio.max())]
        for i, fuente in enumerate(('raw', 'clean', 'retained clean')):
            v = d[d.fuente == fuente].set_index('clase').reindex(_clases()).n
            ax.scatter(np.arange(9)+.2*(i-1), v.clip(lower=1), marker=('o','s','^')[i], label=fuente,
                       c=[COLORES[c] for c in _clases()])
        ax.set_yscale('log'); ax.set_xticks(range(9), _clases(), rotation=90); ax.set_title(isla)
        ax.set_ylabel('Pixels (zero displayed at 1)'); ax.legend(fontsize=7)
    fig.suptitle('Agreement with Dynamic World — class composition')
    _guardar(fig, 'distribucion')


def figura_transicion():
    fig, axes = plt.subplots(3, 1, figsize=(8, 15))
    for ax, isla in zip(axes, ISLAS):
        d = pd.read_csv(METRICAS / f'auditoria_9c_transicion_{isla}.csv')
        matriz = d.pivot(index='crudo', columns='limpio', values='fraccion_fila').reindex(index=_clases(), columns=_clases())
        im = ax.imshow(matriz, vmin=0, vmax=1, cmap='viridis')
        ax.set_xticks(range(9), _clases(), rotation=55, ha='right', fontsize=7)
        ax.set_yticks(range(9), _clases(), fontsize=7); ax.set_title(isla.replace('_', ' ').title())
        fig.colorbar(im, ax=ax, label='Row fraction', shrink=.8)
    fig.suptitle('Agreement with Dynamic World — raw to clean')
    _guardar(fig, 'transicion')


def figura_metricas():
    nombres = {'limpio_vs_crudo': 'clean vs raw', 'estudiante_vs_limpio': 'student vs clean', 'estudiante_vs_crudo': 'student vs raw'}
    for comparacion, titulo in nombres.items():
        fig, axes = plt.subplots(3, 2, figsize=(10, 12), gridspec_kw={'width_ratios':[4, 2]})
        for (ax, soporte), isla in zip(axes, ISLAS):
            d = pd.read_csv(METRICAS / f'auditoria_9c_metricas_{isla}_{comparacion}.csv')
            d = d[(d.semilla == 0) & (d.clase != 'macro_con_soporte')].copy()
            vals = d[['precision','recall','f1','iou']].to_numpy(float)
            cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('lightgrey')
            im = ax.imshow(vals, vmin=0, vmax=1, cmap=cmap, aspect='auto')
            for i,j in np.argwhere(np.isnan(vals)):
                ax.add_patch(Rectangle((j-.5,i-.5),1,1, fill=False, hatch='///', edgecolor='grey', linewidth=0))
            for i,j in np.argwhere(np.isfinite(vals)):
                ax.text(j, i, f'{vals[i,j]:.2f}', ha='center', va='center', fontsize=6,
                        color='white' if vals[i,j] < .5 else 'black')
            ax.set_xticks(range(4), ['Precision','Recall','F1','IoU'], rotation=30)
            ax.set_yticks(range(9), _clases(), fontsize=7)
            ax.set_title(isla.replace('_', ' ').title() + (f" — retained N={int(d.soporte_ref.sum()):,}" if comparacion == 'estudiante_vs_limpio' else ''))
            soporte.barh(np.arange(9), np.maximum(d.soporte_ref.to_numpy(), 1), color='grey')
            soporte.set_xscale('log'); soporte.invert_yaxis(); soporte.set_yticks([])
            soporte.set_xlabel('Reference pixels (0 shown at 1)')
            fig.colorbar(im, ax=ax, shrink=.7)
        fig.suptitle(f'Agreement with Dynamic World — {titulo}, seed 0' + ('\nEvaluated only on retained pixels (low entropy, high temporal coverage); optimistic' if comparacion == 'estudiante_vs_limpio' else ''))
        _guardar(fig, 'metricas_' + comparacion)


def figura_entropia():
    datos = pd.read_csv(METRICAS / 'auditoria_9c_entropia.csv')
    fig, ax = plt.subplots(figsize=(8,5))
    for (clase, anio), d in datos.groupby(['clase','anio']):
        ax.plot(d.entropia, d.cuantil, color=COLORES[clase], alpha=.45)
    for clase in _clases(): ax.plot([], [], color=COLORES[clase], label=clase)
    ax.set(xlabel='Normalized vote entropy', ylabel='Empirical cumulative fraction', title='Agreement with Dynamic World — training entropy by year')
    ax.legend(fontsize=7, ncol=3)
    _guardar(fig, 'entropia_ecdf')


def figura_mapas():
    from .dw_cubo import moda_anual
    from .dw_auditoria import componentes_asentamientos
    fig, axes = plt.subplots(6, 3, figsize=(12, 16))
    for k, isla in enumerate(ISLAS):
        etiquetas, ids, conteos, _, resolucion = componentes_asentamientos(isla)
        with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_2024.npz') as cubo, np.load(RAIZ / f'data/processed/dw_limpio/{isla}_2024.npz') as limpio:
            tierra = cubo['tierra'].astype(bool)
            crudo = moda_anual(cubo['conteos'])
            capas = (tierra & (crudo==6), tierra & (limpio['etiquetas9']==6), tierra & (crudo==6) & limpio['retenido'])
            if ids:
                identificador = ids[0]
            else:
                identificador = int(np.argmax(conteos[1:]) + 1) if len(conteos) > 1 else 0
            coords = np.argwhere(etiquetas == identificador) if identificador else np.empty((0,2), int)
            margen = int(np.ceil(500 / resolucion))
            for fila in range(2):
                for col, (capa, titulo) in enumerate(zip(capas, ('raw','clean','retained original'))):
                    ax = axes[2*k+fila, col]
                    ax.imshow(np.where(tierra, capa.astype(float), np.nan), cmap='Greys', vmin=0, vmax=1, interpolation='nearest')
                    paso = max(1, int(max(tierra.shape)/1200))
                    ax.contour(np.arange(0,tierra.shape[1],paso), np.arange(0,tierra.shape[0],paso), tierra[::paso,::paso], levels=[.5], colors='tab:blue', linewidths=.4)
                    if fila == 1 and len(coords):
                        ax.set_xlim(max(0,coords[:,1].min()-margen), min(tierra.shape[1],coords[:,1].max()+margen))
                        ax.set_ylim(min(tierra.shape[0],coords[:,0].max()+margen), max(0,coords[:,0].min()-margen))
                    x0,x1 = ax.get_xlim(); longitud = abs(x1-x0)*.2*resolucion/1000
                    ax.plot([.06,.26],[.06,.06],color='black',linewidth=2,transform=ax.transAxes)
                    ax.text(.16,.08,f'{longitud:.1f} km',transform=ax.transAxes,ha='center',fontsize=6)
                    ax.text(.96,.95,'N ↑',transform=ax.transAxes,ha='right',va='top')
                    ax.set_title(f"{isla.replace('_',' ').title()} {titulo} — {'island' if fila == 0 else f'component {identificador}'}",fontsize=8)
                    ax.set_axis_off()
    fig.suptitle('Agreement with Dynamic World — built, 2024')
    _guardar(fig, 'mapas_built')


def figura_evidencia():
    datos = pd.read_csv(METRICAS / 'auditoria_9c_inventario_independiente.csv')
    datos['fuente_isla'] = datos.fuente + ' / ' + datos.isla
    val = datos.pivot(index='clase', columns='fuente_isla', values='puede_evaluar').reindex(_clases())
    nums = datos.pivot(index='clase', columns='fuente_isla', values='n_puntos_o_pixeles').reindex(_clases())
    fig, ax = plt.subplots(figsize=(11,5)); ax.imshow(val.astype(float), cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i in range(len(val)):
        for j in range(len(val.columns)):
            if pd.notna(val.iloc[i,j]): ax.text(j,i, f'{"yes" if val.iloc[i,j] else "no"}\n{int(nums.iloc[i,j]):,}',ha='center',va='center',fontsize=6)
    ax.set_xticks(range(len(val.columns)), val.columns, rotation=35, ha='right'); ax.set_yticks(range(9),val.index)
    ax.set_title('Independent validation — evidence available by class'); _guardar(fig,'evidencia')


def figura_validacion():
    fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,isla in zip(axes, ('isabela','fernandina')):
        d = pd.read_csv(METRICAS / f'auditoria_9c_validacion_3c_{isla}.csv')
        for i,(mapa,g) in enumerate(d.groupby('mapa')):
            y = g.recall_muestral.to_numpy()
            ax.errorbar(g.clase + .08*(i-1), y, yerr=[np.maximum(0, y-g.recall_wilson_inferior), np.maximum(0, g.recall_wilson_superior-y)], fmt='o', label=mapa)
        ax.set_xticks([1,2,3],['Rock','Vegetation','Water']); ax.set_ylim(0,1.05); ax.set_title(isla); ax.legend(fontsize=7)
    axes[0].set_ylabel('Unweighted sample recall; Wilson interval')
    fig.suptitle('Independent validation — descriptive, spatial stratified sample')
    _guardar(fig,'validacion_3c')


def figura_muestreo():
    d = pd.read_csv(METRICAS / 'auditoria_9c_diseno_muestreo.csv').drop_duplicates('semiancho').sort_values('semiancho')
    fig, ax = plt.subplots(figsize=(6,4)); ax.plot(d.semiancho,d.n_requerido,'o-')
    ax.set(xlabel='Target half-width',ylabel='Planned sample size per class and stratum',title='Independent validation — normal approximation planning')
    _guardar(fig,'muestreo')


def generar_figuras():
    figura_embudo(); figura_embudo(('water','crops','bare')); figura_distribucion(); figura_transicion()
    figura_metricas(); figura_entropia(); figura_mapas(); figura_evidencia(); figura_validacion(); figura_muestreo()
