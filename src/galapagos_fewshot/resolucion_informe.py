"""Informe de la resolución temporal con todos los modelos: tablas y figuras leídas de los JSON de resultados (plan 92d)."""
import argparse
import ast
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dw_cubo import RAIZ
from .ieee_plots import ANCHO_2COL, guardar, usar_estilo_ieee

CARPETA_MODELOS = RAIZ / 'results/metrics/resolucion_temporal/modelos'
CARPETA_ANUAL = RAIZ / 'results/metrics/rivales_3c'
CARPETA_TABLAS = RAIZ / 'results/metrics/resolucion_temporal'
ISLAS = {'san_cristobal': 'San Cristóbal 2024 (test)', 'isabela': 'Isabela 2024 (zero-shot)', 'fernandina': 'Fernandina 2024 (zero-shot)'}
CONFIGURACIONES = {'trimestral8': 'Quarterly', 'mensual8': 'Monthly', 'movil12': 'Rolling 12 mo.'}
MODELOS = {'rf': ('Random forest', 'Classical ML', 'tab:blue', 'o'), 'knn': ('k-NN', 'Classical ML', 'tab:cyan', 's'),
           'lgbm': ('LightGBM', 'Classical ML', 'tab:purple', '^'), 'xgboost': ('XGBoost', 'Classical ML', 'tab:gray', 'v'),
           'mlp': ('MLP', 'Deep learning', 'tab:green', 'o'), 'unet_pequena': ('U-Net (scratch)', 'Deep learning', 'tab:olive', 's'),
           'unet_r18_aleatoria': ('U-Net R18 (random init)', 'Deep learning', 'tab:brown', '^'),
           'unet_r18_imagenet': ('U-Net R18 (ImageNet)', 'Pretrained', 'tab:orange', 'D'),
           'prithvi': ('Prithvi-EO-2.0-300M-TL (frozen)', 'Pretrained', 'tab:red', '*')}
NOTA = ('Layer 1 is agreement with Dynamic World (the teacher), not accuracy. Layers 2 and 3 compare an annual aggregate with annual references; '
        'there is no independent monthly reference. Mean ± sample s.d. across seeds; no significance tests.')


def cargar(carpeta=CARPETA_MODELOS):
    """Una fila por (modelo, configuración, semilla, isla, conjunto de píxeles) con las tres capas; las capas 2 y 3 usan el agregador principal."""
    filas = []
    for ruta in sorted(Path(carpeta).glob('*_s[0-9].json')):
        r = json.loads(ruta.read_text())
        for isla, por_conjunto in r['capa1'].items():
            agregador = r['agregador_principal'][isla]
            for conjunto, c1 in por_conjunto.items():
                c2 = r['capa2'][isla][agregador].get(conjunto, {})
                c3 = r.get('capa3', {}).get(isla, {}).get(agregador, {}).get(conjunto, {})
                oa = c3.get('metricas', {}).get('OA', {})
                f1_bajo, f1_alto = (c1['pooled']['intervalos_95']['f1_macro'] or [np.nan, np.nan])
                filas.append({'modelo': r['modelo'], 'configuracion': r['configuracion'], 'semilla': r['semilla'], 'isla': isla, 'conjunto': conjunto,
                              'f1_capa1': c1['pooled']['f1_macro'], 'f1_capa1_bajo': f1_bajo, 'f1_capa1_alto': f1_alto, 'kappa_capa1': c1['pooled']['kappa'],
                              'cobertura': c1['cobertura_media_por_ventana'], 'ventanas_validas': c1['ventanas_validas_medias_por_pixel'],
                              'salidas_por_anio': c1['salidas_por_anio'], 'f1_capa2': c2.get('f1_macro', np.nan), 'cobertura_capa2': c2.get('cobertura', np.nan),
                              'oa_capa3': oa.get('estimacion', np.nan), 'oa_capa3_bajo': (oa.get('bootstrap_95') or [np.nan, np.nan])[0],
                              'oa_capa3_alto': (oa.get('bootstrap_95') or [np.nan, np.nan])[1], 'puntos_sin_prediccion': c3.get('puntos_sin_prediccion', np.nan),
                              'agregador': agregador})
    return pd.DataFrame(filas)


def resumen(df, columna, conjunto='propios'):
    """Media, desviación entre semillas y número de semillas de `columna`, por modelo, configuración e isla."""
    sub = df[df.conjunto == conjunto].dropna(subset=[columna])
    return sub.groupby(['modelo', 'configuracion', 'isla'])[columna].agg(media='mean', desviacion='std', semillas='count').reset_index()


def formato(r, islas=tuple(ISLAS)):
    """Tabla de modelo × (configuración, isla) con «media ± desviación entre semillas» (— si hay una sola semilla)."""
    texto = r.assign(texto=[f'{m:.3f} ± {d:.3f}' if d == d else f'{m:.3f} (1 seed)' for m, d in zip(r.media, r.desviacion)])
    ancho = texto.pivot(index='modelo', columns=['configuracion', 'isla'], values='texto')
    columnas = [(c, i) for c in CONFIGURACIONES for i in islas if (c, i) in ancho.columns]
    ancho = ancho.reindex(index=[m for m in MODELOS if m in ancho.index], columns=pd.MultiIndex.from_tuples(columnas))
    ancho.index = [MODELOS[m][0] for m in ancho.index]
    ancho.columns = pd.MultiIndex.from_tuples([(CONFIGURACIONES[c], ISLAS[i].split(' 2024')[0]) for c, i in columnas])
    return ancho


def tabla_cobertura(df):
    """Cobertura y frecuencia de actualización de cada configuración (no dependen del modelo)."""
    sub = df[df.conjunto == 'propios']
    return sub.groupby(['configuracion', 'isla'])[['salidas_por_anio', 'ventanas_validas', 'cobertura']].mean().reset_index()


def tabla_propios_comunes(df):
    """Capa 1: F1 sobre los píxeles de cada método frente a los píxeles comunes a las configuraciones comparadas."""
    ancho = df.pivot_table(index=['modelo', 'configuracion', 'isla'], columns='conjunto', values='f1_capa1', aggfunc='mean')
    return ancho.assign(diferencia=ancho['comunes'] - ancho['propios']).reset_index() if 'comunes' in ancho else ancho.reset_index()


def tabla_anual(carpeta=CARPETA_ANUAL):
    """Protocolo anual (14 variables, entrenamiento 2016-2022): exactitud en los 450 puntos ciegos con su intervalo bootstrap."""
    filas = []
    for isla in ('isabela', 'fernandina'):
        t = pd.read_csv(Path(carpeta) / f'validacion_puntos_{isla}.csv')
        for _, f in t[t.metric == 'OA'].iterrows():
            bajo, alto = ast.literal_eval(f.bootstrap_95)
            filas.append({'isla': isla, 'modelo': f.modelo, 'oa': f.estimate, 'bajo': bajo, 'alto': alto})
    return pd.DataFrame(filas)


def figura_metrica(df, columna, etiqueta_y, islas, conjunto='propios'):
    """Una curva por modelo a lo largo de las configuraciones (barras = desviación entre semillas), un panel por isla."""
    usar_estilo_ieee()
    r = resumen(df, columna, conjunto)
    fig, ejes = plt.subplots(1, len(islas), figsize=(ANCHO_2COL, 3.0), sharey=True, squeeze=False)
    for eje, isla in zip(ejes[0], islas):
        for modelo, (nombre, _, color, marcador) in MODELOS.items():
            s = r[(r.modelo == modelo) & (r.isla == isla)].set_index('configuracion')
            x = [i for i, c in enumerate(CONFIGURACIONES) if c in s.index]
            if x:
                cfgs = [c for c in CONFIGURACIONES if c in s.index]
                eje.errorbar(x, s.loc[cfgs, 'media'], yerr=s.loc[cfgs, 'desviacion'], color=color, marker=marcador, ms=3, lw=0.8, capsize=1.5, label=nombre)
        eje.set_xticks(range(len(CONFIGURACIONES)), list(CONFIGURACIONES.values()))
        eje.set_title(ISLAS[isla], fontsize=7)
    ejes[0, 0].set_ylabel(etiqueta_y)
    ajustes, nombres = ejes[0, 0].get_legend_handles_labels()
    fig.legend(ajustes, nombres, loc='lower center', ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    return fig


def figura_cobertura(df):
    """Cobertura media por ventana de cada configuración y número de salidas por año."""
    usar_estilo_ieee()
    t = tabla_cobertura(df)
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_2COL, 2.6))
    anchura = 0.25
    for i, isla in enumerate(ISLAS):
        s = t[t.isla == isla].set_index('configuracion').reindex([c for c in CONFIGURACIONES if c in set(t.configuracion)])
        ejes[0].bar(np.arange(len(s)) + i * anchura, s.cobertura, anchura, label=ISLAS[isla].split(' 2024')[0])
        ejes[1].bar(np.arange(len(s)) + i * anchura, s.ventanas_validas, anchura)
    for eje, etiqueta in zip(ejes, ('Mean coverage per window', 'Valid windows per pixel and year')):
        eje.set_xticks(np.arange(len(s)) + anchura, [CONFIGURACIONES[c] for c in s.index])
        eje.set_ylabel(etiqueta)
    ejes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    return fig


def generar(carpeta=CARPETA_MODELOS, tablas=CARPETA_TABLAS):
    """Escribe las tablas (CSV) y las figuras (results/figures) y devuelve los resultados para mostrarlos."""
    df = cargar(carpeta)
    tablas = Path(tablas)
    tablas.mkdir(parents=True, exist_ok=True)
    salidas = {'capa1': resumen(df, 'f1_capa1'), 'capa1_comunes': resumen(df, 'f1_capa1', 'comunes'), 'capa2': resumen(df, 'f1_capa2'),
               'capa3': resumen(df, 'oa_capa3'), 'cobertura': tabla_cobertura(df), 'propios_comunes': tabla_propios_comunes(df), 'anual': tabla_anual()}
    for nombre, tabla in salidas.items():
        tabla.to_csv(tablas / f'informe_{nombre}.csv', index=False)
    figuras = {'informe_capa1_concordancia_dw': figura_metrica(df, 'f1_capa1', 'Macro-F1 vs. Dynamic World (layer 1)', list(ISLAS)),
               'informe_capa2_consenso_anual': figura_metrica(df, 'f1_capa2', 'Macro-F1 vs. WorldCover∩Esri (layer 2)', list(ISLAS)),
               'informe_capa3_puntos': figura_metrica(df, 'oa_capa3', 'Overall accuracy, 450 points (layer 3)', ['isabela', 'fernandina']),
               'informe_cobertura': figura_cobertura(df)}
    for nombre, figura in figuras.items():
        guardar(figura, nombre)
    return df, salidas, figuras


# ---------------------------------------------------------------------------------------------------------------------------------------
# Tablas LaTeX y macros de cifras para el manuscrito (paper/generated/): el texto del artículo no lleva números tecleados a mano.
CARPETA_PAPER = RAIZ / 'paper/generated'
ABREVIATURA_CONFIG = {'trimestral8': 'Q', 'mensual8': 'M', 'movil12': 'R'}
CLAVE_CONFIG = {'trimestral8': 'Tri', 'mensual8': 'Men', 'movil12': 'Mov'}
CLAVE_ISLA = {'san_cristobal': 'SC', 'isabela': 'Isa', 'fernandina': 'Fer'}
NOMBRE_ISLA = {'san_cristobal': r'San Crist\'obal', 'isabela': 'Isabela', 'fernandina': 'Fernandina'}
CORTO = {'rf': 'Random forest', 'knn': r'$k$-NN', 'lgbm': 'LightGBM', 'xgboost': 'XGBoost', 'mlp': 'MLP', 'unet_pequena': 'U-Net (scratch)',
         'unet_r18_aleatoria': 'U-Net R18 (random)', 'unet_r18_imagenet': 'U-Net R18 (ImageNet)', 'prithvi': 'Prithvi-EO-2.0 (frozen)'}
FEW_SHOT = {'mlp': 'fsce', 'unet_pequena': 'fs_unet_pequena', 'unet_r18_aleatoria': 'fs_unet_r18_aleatoria', 'unet_r18_imagenet': 'fs_unet_r18_imagenet',
            'prithvi': 'fs_prithvi'}
PUNTOS_ANUAL = {'Dynamic World (product)': 'Dynamic World product', 'Dynamic World (local model)': 'Dynamic World model (Sentinel-2, local run)',
                'MLP-CE': 'MLP', 'XGBoost': 'XGBoost', 'Random Forest': 'Random forest', 'LightGBM': 'LightGBM', 'k-NN': r'$k$-NN',
                'U-Net (scratch)': 'U-Net (scratch)', 'U-Net ResNet-18 (random init)': 'U-Net R18 (random)',
                'U-Net ResNet-18 (ImageNet)': 'U-Net R18 (ImageNet)', 'Prithvi-EO-2.0-300M-TL (frozen encoder)': 'Prithvi-EO-2.0 (frozen)'}


def macro(nombre, valor):
    if not re.fullmatch('[A-Za-z]+', nombre):
        raise ValueError(f'Nombre de macro inválido (solo letras): {nombre}')
    return f'\\newcommand{{\\{nombre}}}{{{valor}}}'


def tabla_capas_latex(r, islas, decimales=3):
    """Modelo × (isla, configuración) con la media entre semillas; los modelos van agrupados por familia y el mejor de cada columna en negrita."""
    ancho = r.pivot(index='modelo', columns=['isla', 'configuracion'], values='media')
    columnas = [(i, c) for i in islas for c in CONFIGURACIONES if (i, c) in ancho.columns]
    mejor = {col: ancho[col].max() for col in columnas}
    por_isla = [(i, sum(1 for c in columnas if c[0] == i)) for i in islas if any(c[0] == i for c in columnas)]
    lineas = [r'\begin{tabular}{l' + 'c' * len(columnas) + '}', r'\toprule',
              ' & ' + ' & '.join(rf'\multicolumn{{{n}}}{{c}}{{{NOMBRE_ISLA[i]}}}' for i, n in por_isla) + r' \\',
              ' '.join(rf'\cmidrule(lr){{{2 + sum(n for _, n in por_isla[:k])}-{1 + sum(n for _, n in por_isla[:k + 1])}}}' for k in range(len(por_isla))),
              'Model & ' + ' & '.join(ABREVIATURA_CONFIG[c] for _, c in columnas) + r' \\', r'\midrule']
    familia_previa = None
    for modelo, (_, familia, _, _) in MODELOS.items():
        if modelo not in ancho.index:
            continue
        if familia_previa not in (None, familia):
            lineas.append(r'\midrule')
        familia_previa = familia
        celdas = [(f'\\textbf{{{ancho.loc[modelo, col]:.{decimales}f}}}' if ancho.loc[modelo, col] == mejor[col] else f'{ancho.loc[modelo, col]:.{decimales}f}')
                  if ancho.loc[modelo, col] == ancho.loc[modelo, col] else '--' for col in columnas]
        lineas.append(CORTO[modelo] + ' & ' + ' & '.join(celdas) + r' \\')
    return '\n'.join(lineas + [r'\bottomrule', r'\end{tabular}']) + '\n'


def tabla_cobertura_latex(df):
    t = tabla_cobertura(df)
    islas = [i for i in CLAVE_ISLA if i in set(t.isla)]
    n = len(islas)
    lineas = [r'\begin{tabular}{lc' + 'c' * 2 * n + '}', r'\toprule',
              r' & Outputs & \multicolumn{%d}{c}{Mean coverage per window} & \multicolumn{%d}{c}{Valid windows per pixel and year} \\' % (n, n),
              r'\cmidrule(lr){3-%d}\cmidrule(lr){%d-%d}' % (2 + n, 3 + n, 2 + 2 * n),
              'Configuration & per year & ' + ' & '.join([NOMBRE_ISLA[i] for i in islas] * 2) + r' \\', r'\midrule']
    for config, nombre in CONFIGURACIONES.items():
        s = t[t.configuracion == config].set_index('isla')
        if s.empty:
            continue
        lineas.append(f"{nombre} & {int(s.salidas_por_anio.iloc[0])} & " + ' & '.join(f'{s.loc[i, "cobertura"]:.2f}' for i in islas) + ' & '
                      + ' & '.join(f'{s.loc[i, "ventanas_validas"]:.1f}' for i in islas) + r' \\')
    return '\n'.join(lineas + [r'\bottomrule', r'\end{tabular}']) + '\n'


def tabla_anual_latex(anual):
    lineas = [r'\begin{tabular}{lcc}', r'\toprule', r'Model & Isabela & Fernandina \\', r'\midrule']
    ancho = anual.pivot(index='modelo', columns='isla', values=['oa', 'bajo', 'alto'])
    for original, corto in PUNTOS_ANUAL.items():
        if original in ancho.index:
            if corto == 'MLP':
                lineas.append(r'\midrule')
            lineas.append(corto + ' & ' + ' & '.join(f"{ancho.loc[original, ('oa', i)]:.3f} [{ancho.loc[original, ('bajo', i)]:.3f}, {ancho.loc[original, ('alto', i)]:.3f}]"
                                                   for i in ('isabela', 'fernandina')) + r' \\')
    return '\n'.join(lineas + [r'\bottomrule', r'\end{tabular}']) + '\n'


def fewshot_anual(carpeta=CARPETA_ANUAL):
    """F1 macro frente al consenso WorldCover∩Esri tras el few-shot (10, 20, 50 y 100 píxeles por clase), una fila por semilla."""
    filas = []
    for isla in ('isabela', 'fernandina'):
        for modelo, prefijo in FEW_SHOT.items():
            for k in (10, 20, 50, 100):
                for ruta in sorted(Path(carpeta).glob(f'transferencia_{isla}_{prefijo}_{k}_[0-9].json')):
                    filas.append({'isla': isla, 'modelo': modelo, 'k': k, 'semilla': int(ruta.stem[-1]), 'f1': json.loads(ruta.read_text())['f1_macro']})
    return pd.DataFrame(filas)


def tabla_fewshot_latex(fs):
    medias = fs.groupby(['modelo', 'isla', 'k']).f1.mean()
    columnas = [(i, k) for i in ('isabela', 'fernandina') for k in (10, 20, 50, 100)]
    lineas = [r'\begin{tabular}{lcccccccc}', r'\toprule', r' & \multicolumn{4}{c}{Isabela} & \multicolumn{4}{c}{Fernandina} \\', r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
              'Model & ' + ' & '.join(str(k) for _, k in columnas) + r' \\', r'\midrule']
    for modelo in FEW_SHOT:
        if modelo in medias.index.get_level_values(0):
            lineas.append(CORTO[modelo] + ' & ' + ' & '.join(f'{medias[(modelo, i, k)]:.3f}' for i, k in columnas) + r' \\')
    return '\n'.join(lineas + [r'\bottomrule', r'\end{tabular}']) + '\n'


def bloques_por_grupo(carpeta=RAIZ / 'results/stage1b_registro'):
    """Número de bloques de 1920 m por isla y grupo de las particiones congeladas."""
    cuenta = {}
    for isla, archivo in (('san_cristobal', 'particiones_sc.csv'), ('isabela', 'particiones_isabela.csv'), ('fernandina', 'particiones_fernandina.csv')):
        for fila in csv.DictReader(open(Path(carpeta) / archivo, encoding='utf-8')):
            cuenta[(isla, fila['grupo'])] = cuenta.get((isla, fila['grupo']), 0) + 1
    return cuenta


def cifras_latex(df, anual, bloques, fs=None):
    """Macros con las cifras que cita el texto: cobertura, medias de los modelos por capa y configuración, intervalos del anual y bloques."""
    nombres = {'entrenamiento': 'Train', 'validacion': 'Val', 'prueba': 'Test', 'adaptacion': 'Adapt', 'evaluacion': 'Eval'}
    lineas = [macro(f'Bloques{CLAVE_ISLA[i]}{nombres[g]}', n) for (i, g), n in sorted(bloques.items())]
    for columna, prefijo, decimales in (('f1_capa1', 'Uno', 3), ('f1_capa2', 'Dos', 3), ('oa_capa3', 'Tres', 3)):
        r = resumen(df, columna)
        for (config, isla), g in r.groupby(['configuracion', 'isla']):
            lineas.append(macro(f'{prefijo}Media{CLAVE_CONFIG[config]}{CLAVE_ISLA[isla]}', f'{g.media.mean():.{decimales}f}'))
        lineas.append(macro(f'{prefijo}DesvMax', f'{r.desviacion.max():.2f}'))
    for (config, isla), g in tabla_cobertura(df).groupby(['configuracion', 'isla']):
        lineas.append(macro(f'Cob{CLAVE_CONFIG[config]}{CLAVE_ISLA[isla]}', f'{g.cobertura.iloc[0]:.2f}'))
        lineas.append(macro(f'Ven{CLAVE_CONFIG[config]}{CLAVE_ISLA[isla]}', f'{g.ventanas_validas.iloc[0]:.1f}'))
    for columna, prefijo in (('f1_capa2', 'Dos'), ('oa_capa3', 'Tres')):
        medias = resumen(df, columna).groupby(['isla', 'configuracion']).media.mean()
        lineas.append(macro(f'{prefijo}RangoMax', f"{max(g.max() - g.min() for _, g in medias.groupby(level='isla') if len(g) > 1):.2f}"))
    if fs is not None and len(fs):
        ganancia = fs.groupby(['modelo', 'isla', 'k']).f1.mean().unstack('k')
        lineas.append(macro('FewGanMax', f'{(ganancia[100] - ganancia[10]).max():.2f}'))
        lineas.append(macro('FewGanMin', f'{(ganancia[100] - ganancia[10]).min():.2f}'))
    lineas.append(macro('SemillasPixel', int(df[df.modelo == 'rf'].semilla.nunique())))
    lineas.append(macro('SemillasProfundo', int(df[df.modelo == 'prithvi'].semilla.nunique())))
    for original, clave in (('Prithvi-EO-2.0-300M-TL (frozen encoder)', 'Prithvi'), ('U-Net ResNet-18 (ImageNet)', 'UNetImNet'), ('MLP-CE', 'MLP'), ('Dynamic World (product)', 'DWProd')):
        for isla, ci in (('isabela', 'Isa'), ('fernandina', 'Fer')):
            f = anual[(anual.modelo == original) & (anual.isla == isla)]
            if len(f):
                lineas += [macro(f'OA{clave}{ci}', f'{f.oa.iloc[0]:.3f}'), macro(f'OA{clave}{ci}Lo', f'{f.bajo.iloc[0]:.3f}'), macro(f'OA{clave}{ci}Hi', f'{f.alto.iloc[0]:.3f}')]
    return '\n'.join(lineas) + '\n'


def escribir_latex(df=None, destino=CARPETA_PAPER):
    """Escribe las tablas y las macros de cifras del manuscrito en paper/generated/ (el texto solo las referencia)."""
    df = cargar() if df is None else df
    anual, fs, destino = tabla_anual(), fewshot_anual(), Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    archivos = {'tabla_resolucion_cobertura.tex': tabla_cobertura_latex(df),
                'tabla_resolucion_capa1.tex': tabla_capas_latex(resumen(df, 'f1_capa1'), list(ISLAS)),
                'tabla_resolucion_capa2.tex': tabla_capas_latex(resumen(df, 'f1_capa2'), list(ISLAS)),
                'tabla_resolucion_capa3.tex': tabla_capas_latex(resumen(df, 'oa_capa3'), ['isabela', 'fernandina']),
                'tabla_anual_puntos.tex': tabla_anual_latex(anual), 'tabla_anual_fewshot.tex': tabla_fewshot_latex(fs),
                'cifras_resolucion.tex': cifras_latex(df, anual, bloques_por_grupo(), fs)}
    for nombre, texto in archivos.items():
        (destino / nombre).write_text(texto, encoding='utf-8')
    return archivos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('orden', choices=['latex', 'informe'])
    args = parser.parse_args()
    if args.orden == 'latex':
        print('\n'.join(escribir_latex()))
    else:
        generar()


if __name__ == '__main__':
    main()
