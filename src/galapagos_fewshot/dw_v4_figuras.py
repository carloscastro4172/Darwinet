"""Selection-set figures for the preregistered v4 analysis."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from affine import Affine

from .dw_cubo import RAIZ, moda_anual, entropia_votos, f_valid, mascara_tau
from .dw_limpieza import mascara_bloques
from .dw_mensual import _clases
from .dw_v4 import _config, _etapa, _pool_umbral, _seleccion_pool
from .ieee_plots import usar_estilo_ieee, guardar

COLORES = ['#419bdf', '#397d49', '#88b053', '#7a87c6', '#e49635', '#dfc35a', '#c4281b', '#a59b8f', '#b39fe1']
ETIQUETAS_DESTINO = {
    'sc_prueba': 'San Cristóbal test 2024',
    'isabela': 'Isabela evaluation 2024',
    'fernandina': 'Fernandina evaluation 2024',
}


def _guardar(fig, nombre, *, reemplazar=False):
    for ext in ('pdf', 'png'):
        if not reemplazar and (RAIZ / f'results/figures/{nombre}.{ext}').exists():
            raise FileExistsError(nombre)
    guardar(fig, nombre)
    plt.close(fig)


def embudo():
    etapa = _etapa()
    pool, tau = np.zeros(9, int), np.zeros(9, int)
    for anio in etapa['anios']['entrenamiento']:
        with np.load(RAIZ / f'data/processed/dw_cubo/san_cristobal_{anio}.npz') as cubo:
            forma = cubo['meses_validos'].shape
            bloques = mascara_bloques(forma, Affine(*cubo['transform']), etapa['particiones']['bloque_m'],
                                       RAIZ / 'results/stage1b_registro/particiones_sc.csv', 'entrenamiento')
            idx = np.flatnonzero(bloques)
            votos = cubo['conteos'].reshape(9, -1)[:, idx]
            h = entropia_votos(votos)
            moda = moda_anual(votos)
            valido = np.isfinite(h)
            vt = valido & mascara_tau(f_valid(cubo['meses_validos'].ravel()[idx]), _config()['tau'])
            pool += np.bincount(moda[valido], minlength=9)[:9]
            tau += np.bincount(moda[vt], minlength=9)[:9]
    p = _pool_umbral()
    mask_v3 = np.zeros(len(p['H']), dtype=bool)
    for anio in etapa['anios']['entrenamiento']:
        posiciones = np.flatnonzero(p['anio'] == anio)
        with np.load(RAIZ / f'data/processed/dw_limpio/san_cristobal_{anio}.npz') as limpio:
            mask_v3[posiciones] = limpio['retenido'].ravel()[p['indice'][posiciones]]
    masks = {'v3': mask_v3}
    claves = (p['anio'].astype(np.int64) << 32) | p['indice']
    for filtro in _config()['filtros'][1:]:
        masks[filtro] = np.isin(claves, _seleccion_pool(filtro)[0], kind='sort')
    usar_estilo_ieee()
    fig, axs = plt.subplots(3, 3, figsize=(11, 8), constrained_layout=True)
    for c, ax in enumerate(axs.flat):
        valores = [pool[c], tau[c]] + [int(np.sum(mask & (p['moda'] == c))) for mask in masks.values()]
        ax.bar(np.arange(len(valores)), valores, color=COLORES[c])
        ax.set_yscale('symlog', linthresh=1)
        ax.set_xticks(np.arange(len(valores)), ['Pool', 'tau'] + list(masks), rotation=60)
        ax.set_title(_clases()[c])
        ax.set_ylabel('Training-block pixels')
    fig.suptitle('Retention by original class; denominator: training-block pixels with votes')
    _guardar(fig, 'v4_embudo')


def soporte(rejilla):
    usar_estilo_ieee()
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    x = np.arange(9)
    for j, m in enumerate(['v3'] + _config()['esquemas_cuota']):
        parte = rejilla[(rejilla.muestreador == m) & (rejilla.filtro == 'v3')]
        valores = np.array([parte[f'n_clase_{i}'].iloc[0] for i in range(9)])
        ax.bar(x + (j-1.5)*.19, np.maximum(valores, .5), .19, color=COLORES, alpha=1-j*.17, label=m)
        for i in np.flatnonzero(valores == 0):
            ax.text(x[i] + (j-1.5)*.19, .6, '0', ha='center', fontsize=6)
    ax.set_yscale('log'); ax.set_ylabel('Training pixels (zero marked)')
    ax.set_xticks(x, _clases(), rotation=40, ha='right'); ax.legend(title='Sampler')
    _guardar(fig, 'v4_soporte')


def sensibilidad(rejilla, *, reemplazar=False, solo_curva=False):
    usar_estilo_ieee()
    filtros = _config()['filtros'][1:]
    sub = rejilla[rejilla.muestreador == 'v3']
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for i, clase in enumerate(_clases()):
        valores = [sub[sub.filtro == f][f'retenido_clase_{i}'].mean() for f in filtros]
        axs[0].plot(_config()['cuantiles'], valores, marker='o', label=clase, color=COLORES[i])
    axs[0].set_yscale('symlog', linthresh=1); axs[0].set_ylabel('Retained training pixels (v3 sample)')
    axs[0].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=6)
    medias = [sub[sub.filtro == f].f1_macro.mean() for f in filtros]
    mins = [sub[sub.filtro == f].f1_macro.min() for f in filtros]
    maxs = [sub[sub.filtro == f].f1_macro.max() for f in filtros]
    axs[1].plot(_config()['cuantiles'], medias, marker='o', label='alternative filter'); axs[1].fill_between(_config()['cuantiles'], mins, maxs, alpha=.2)
    axs[1].axhline(sub[sub.filtro == 'v3'].f1_macro.mean(), linestyle='--', color='black', label='v3 filter')
    axs[1].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7)
    axs[1].set_ylabel('Macro F1, selection set\n(validation agreement with Dynamic World)')
    for ax in axs: ax.set_xlabel('Entropy quantile q')
    _guardar(fig, 'v4_sensibilidad', reemplazar=reemplazar)
    if solo_curva:
        return
    tabla = rejilla.pivot_table(index='muestreador', columns='filtro', values='f1_macro').reindex(index=['v3'] + _config()['esquemas_cuota'], columns=_config()['filtros'])
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    im = ax.imshow(tabla, aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(tabla.columns)), tabla.columns); ax.set_yticks(range(len(tabla.index)), tabla.index)
    for i in range(len(tabla.index)):
        for j in range(len(tabla.columns)):
            ax.text(j, i, f'{tabla.iloc[i,j]:.3f}', ha='center', va='center', color='white')
    ax.set_title('Exploratory: selection set agreement with Dynamic World'); fig.colorbar(im, ax=ax, label='Macro F1')
    _guardar(fig, 'v4_superficie', reemplazar=reemplazar)


def generar_figuras():
    rejilla = pd.read_csv(RAIZ / 'results/metrics/v4/seleccion_rejilla.csv')
    embudo(); soporte(rejilla); sensibilidad(rejilla)


def figuras_fase_b(*, reemplazar=False):
    """Renderiza las figuras de fase B a partir de los resultados congelados."""
    from scipy.stats import t
    from matplotlib.lines import Line2D
    raiz = RAIZ / 'results/metrics/v4'
    exps = ['E0', 'E1', 'E2', 'E3']
    etiquetas = ETIQUETAS_DESTINO
    destinos = tuple(etiquetas)
    formas = ['o', 's', '^', 'D']
    nombres = _clases()
    metricas = {d: pd.read_csv(raiz / f'metricas_{d}.csv', dtype={'clase': str}) for d in destinos}
    usar_estilo_ieee()
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    x = np.arange(9)
    for j, e in enumerate(exps):
        if e == 'E0':
            d = json.loads((RAIZ / _config()['presupuesto_fuente']).read_text())
        else:
            d = json.loads((raiz / f'entrenamiento_{e}_0.json').read_text())
        valores = np.asarray(d['conteos_clase'])
        ax.bar(x+(j-1.5)*.19, np.maximum(valores, .5), .19, color=COLORES, alpha=1-j*.17, label=e)
        for i in np.flatnonzero(valores == 0):
            ax.text(x[i]+(j-1.5)*.19, .6, '0', ha='center', fontsize=6)
    ax.set_yscale('log'); ax.set_ylabel('Training pixels; zero marked'); ax.set_xticks(x, nombres, rotation=40, ha='right'); ax.legend()
    _guardar(fig, 'v4_b_soporte', reemplazar=reemplazar)
    for destino, df in metricas.items():
        df = df[(df.poblacion == 'P_todos') & df.experimento.isin(exps) & df.clase.isin([str(i) for i in range(9)])]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, constrained_layout=True)
        for k, metric in enumerate(('f1','iou')):
            for j, exp in enumerate(exps):
                rows = df[df.experimento == exp]
                for i in range(9):
                    values = rows.loc[rows.clase == str(i), metric].dropna().to_numpy()
                    if len(values):
                        err = float(t.ppf(.975, len(values)-1)*np.std(values, ddof=1)/np.sqrt(len(values))) if len(values)>1 else 0
                        axes[k].errorbar(float(values.mean()), i+(j-1.5)*.17, xerr=err, fmt=formas[j], color=COLORES[i], markersize=4, capsize=2)
            axes[k].set_xlim(0, 1); axes[k].set_xlabel(metric.upper() + ' (mean, 95% CI across seeds)')
            axes[k].set_yticks(range(9), nombres)
        fig.legend(handles=[Line2D([0],[0],marker=formas[j],linestyle='',color='black',label=e) for j,e in enumerate(exps)], loc='outside right upper', title='Experiment')
        fig.suptitle(f'{etiquetas[destino]}: agreement with Dynamic World; all valid pixels')
        _guardar(fig, f'v4_b_por_clase_{destino}', reemplazar=reemplazar)
    rejilla = pd.read_csv(raiz / 'seleccion_rejilla.csv')
    sub = rejilla[rejilla.muestreador == 'v3']
    filtros = _config()['filtros'][1:]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for i, clase in enumerate(nombres):
        axs[0].plot(_config()['cuantiles'], [sub[sub.filtro == f][f'retenido_clase_{i}'].mean() for f in filtros], marker='o', color=COLORES[i], label=clase)
    axs[0].set_yscale('symlog', linthresh=1); axs[0].set_ylabel('Retained training pixels (v3 sample)')
    axs[0].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=6)
    vals = [sub[sub.filtro == f].f1_macro.to_numpy() for f in filtros]
    axs[1].plot(_config()['cuantiles'], [v.mean() for v in vals], marker='o', label='alternative filter')
    axs[1].fill_between(_config()['cuantiles'], [v.min() for v in vals], [v.max() for v in vals], alpha=.2)
    axs[1].axhline(sub[sub.filtro == 'v3'].f1_macro.mean(), linestyle='--', color='black', label='v3 filter')
    axs[1].set_ylabel('Macro F1, selection set\n(agreement with Dynamic World)')
    axs[1].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7)
    for ax in axs: ax.set_xlabel('Entropy quantile q')
    _guardar(fig, 'v4_b_sensibilidad', reemplazar=reemplazar)
    for destino in destinos:
        with np.load(raiz / f'matrices_{destino}.npz') as mats:
            fig, axs = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
            for ax, exp in zip(axs, ('E0','E3')):
                cm = sum(mats[f'P_todos_{exp}_{s}'] for s in _config()['semillas_modelo'])
                den = cm.sum(axis=1, keepdims=True)
                norm = np.divide(cm, den, out=np.zeros_like(cm, dtype=float), where=den>0)
                im = ax.imshow(norm, vmin=0, vmax=1, cmap='Blues')
                ax.set_xticks(range(9), nombres, rotation=90); ax.set_yticks(range(9), nombres)
                ax.set_title(f'{exp}; N={int(cm.sum())} across seeds'); ax.set_xlabel('Predicted'); ax.set_ylabel('DW clean')
            fig.colorbar(im, ax=axs, label='Row-normalized frequency')
            fig.suptitle(f'{etiquetas[destino]}: agreement with Dynamic World')
            _guardar(fig, f'v4_b_matrices_{destino}', reemplazar=reemplazar)
    mapas_zoom_v4(reemplazar=reemplazar)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for i, destino in enumerate(destinos):
        df = metricas[destino]
        for j, exp in enumerate(exps):
            v = df[(df.poblacion == 'P_todos') & (df.experimento == exp) & (df.clase == 'macro_con_soporte')].f1.to_numpy()
            ax.scatter(np.full(len(v), i*5+j), v, label=exp if i == 0 else None, s=16)
    ax.set_xticks([i*5+1.5 for i in range(len(destinos))], [etiquetas[d] for d in destinos]); ax.set_ylabel('Macro F1 per seed; DW agreement'); ax.legend()
    _guardar(fig, 'v4_b_incertidumbre', reemplazar=reemplazar)
    control = pd.read_csv(raiz / 'control_fernandina.csv')
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    colores_exp = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00']
    modelos_control = ['E0', 'E1', 'E2', 'E2b', 'E3']
    for fila, territorio in enumerate(('evaluation blocks', 'full land')):
        for col, clase in enumerate(('crops', 'built')):
            ax = axs[fila, col]
            for j, (exp, color) in enumerate(zip(modelos_control, colores_exp)):
                d = control[(control.territorio == territorio) & (control.experimento == exp) & (control.fuente == exp)].sort_values('semilla')
                valores = d['n_' + clase].to_numpy()
                ax.scatter(j + np.linspace(-.16, .16, len(valores)), valores, color=color, s=18, marker='o')
                ax.plot([j-.2, j+.2], [valores.mean()]*2, color='black', linewidth=2, linestyle='-')
            for fuente, estilo in (('DW raw', '--'), ('DW clean', ':')):
                referencia = control[(control.territorio == territorio) & (control.experimento == 'E0') & (control.fuente == fuente)]
                ax.axhline(referencia['n_' + clase].iloc[0], color='#555555', linestyle=estilo, label=fuente)
            muestra = control[(control.territorio == territorio) & (control.experimento == 'E0') & (control.fuente == 'E0')].iloc[0]
            ax.set_title(f"{territorio.title()} — {clase}; predicted N={int(muestra.n_predichos)}, land N={int(muestra.n_tierra)}")
            ax.set_xticks(range(len(modelos_control)), modelos_control); ax.set_ylabel('Predicted pixels')
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside right upper', fontsize=7)
    fig.suptitle('Fernandina: seed points and black mean; common predicted pixels')
    _guardar(fig, 'v4_b_fernandina', reemplazar=reemplazar)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, constrained_layout=True)
    for ax, destino in zip(axs, destinos):
        d = pd.read_csv(raiz / f'contrastes_{destino}.csv', dtype={'clase':str})
        d = d[(d.clase == 'macro') & d.contraste.isin(['E1-E0','E2-E0','E3-E0','interaccion_E0'])].set_index('contraste')
        d = d.reindex(['E1-E0','E2-E0','E3-E0','interaccion_E0'])
        ax.hlines(np.arange(4), d.ic95_inferior, d.ic95_superior); ax.plot(d.delta, np.arange(4), 'o')
        ax.axvline(0, color='black', linewidth=.5); ax.set_yticks(range(4), ['E1 − E0', 'E2 − E0', 'E3 − E0', 'interaction (E3−E2)−(E1−E0)']); ax.set_title(etiquetas[destino]); ax.set_xlabel('Delta macro F1; block bootstrap 95% CI')
    fig.suptitle('Ablation: agreement with Dynamic World')
    _guardar(fig, 'v4_b_ablacion', reemplazar=reemplazar)


def _mapa_zoom(destino, nombre, *, reemplazar=False):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    from scipy import ndimage

    carpeta = RAIZ / 'results/models/v4'
    clases = _clases()
    clase = clases.index(nombre)
    semilla = _config()['semillas_modelo'][0]
    with np.load(carpeta / f'datos_{destino}.npz') as d, \
         np.load(carpeta / f'pred_{destino}_E0_{semilla}.npz') as p0, \
         np.load(carpeta / f'pred_{destino}_E3_{semilla}.npz') as p3:
        limpio, zona, a, b = d['y'], d['grupo_mask'], p0['pred'], p3['pred']
        fuentes = [('DW clean', limpio), ('E0', a), ('E3', b)]
        paneles = [('E0', a), ('E3', b), ('DW clean', limpio)]
        if destino == 'fernandina':
            paneles.append(('DW raw', d['cruda']))
        if destino == 'fernandina' and nombre == 'built':
            fuentes = [paneles[-1], ('E3', b)]
        for fuente, imagen in fuentes:
            mascara = zona & (imagen == clase)
            if mascara.any():
                ubicacion = f'Component selected from {fuente}'
                break
        else:
            mascara = zona & (a < len(clases))
            if not mascara.any():
                raise ValueError('No hay píxeles de evaluación para el zoom')
            ubicacion = 'Valid evaluation pixels shown because no target component was found'
        componentes, _ = ndimage.label(mascara)
        tamanos = np.bincount(componentes.ravel()); tamanos[0] = 0
        rr, cc = np.where(componentes == tamanos.argmax())
        r, c = int(np.median(rr)), int(np.median(cc))
        lado = max(40, int(max(rr.max()-rr.min(), cc.max()-cc.min()) / 2) + 15)
        r0,r1,c0,c1 = max(0,r-lado),min(limpio.shape[0],r+lado),max(0,c-lado),min(limpio.shape[1],c+lado)
        usar_estilo_ieee()
        cmap = ListedColormap(COLORES); cmap.set_bad('white')
        transform = Affine(*d['transform'])
        extent = (0, (c1-c0)*abs(transform.a)/1000, (r1-r0)*abs(transform.e)/1000, 0)
        fig, axs = plt.subplots(1, len(paneles), figsize=(3*len(paneles)+1, 4),
                                sharex=True, sharey=True, constrained_layout=True)
        for ax, (titulo, imagen) in zip(axs, paneles):
            vista = imagen[r0:r1,c0:c1]
            mascarada = np.ma.masked_where((vista >= len(clases)) | ~zona[r0:r1,c0:c1], vista)
            ax.imshow(mascarada, cmap=cmap, norm=BoundaryNorm(np.arange(len(clases)+1)-.5, len(clases)),
                      extent=extent, interpolation='nearest')
            ax.set_title(titulo)
        leyenda = [Patch(facecolor=color, label=clase) for clase, color in zip(clases, COLORES)]
        leyenda.append(Patch(facecolor='white', edgecolor='gray', label='Outside evaluation or no data'))
        fig.legend(handles=leyenda, loc='outside right upper', title='Land cover')
        fig.supxlabel('Distance east within zoom (km)')
        fig.supylabel('Distance south within zoom (km)')
        fig.suptitle(f'{ETIQUETAS_DESTINO[destino]}. {nombre} zoom, seed {semilla}. {ubicacion}.')
        _guardar(fig, f'v4_b_mapa_{destino}_{nombre}', reemplazar=reemplazar)


def mapas_zoom_v4(*, reemplazar=False):
    for destino in ETIQUETAS_DESTINO:
        for clase in ('built', 'crops'):
            _mapa_zoom(destino, clase, reemplazar=reemplazar)


def mapa_built_fernandina():
    """Renderiza el zoom seleccionado con Dynamic World crudo."""
    _mapa_zoom('fernandina', 'built')
