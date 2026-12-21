"""Informe de la resolución temporal con todos los modelos: tablas y figuras leídas de los JSON de resultados (plan 92d)."""
import ast
import json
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
