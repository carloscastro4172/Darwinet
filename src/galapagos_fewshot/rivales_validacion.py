"""Validación ciega (450 puntos por isla) de todos los modelos con los estimadores de validacion_evaluar."""
import argparse

import pandas as pd
import yaml

from .dw_cubo import RAIZ
from .validacion_evaluar import _leer_etiquetas, bootstrap_estratificado, estimar_srs, validar_etiquetas

METRICAS = ['OA'] + [f'{m}_{i}' for m in ('UA', 'PA') for i in (1, 2, 3)]
MODELOS = {'Dynamic World (product)': 'clase_dw', 'Dynamic World (local model)': 'clase_dwlocal',
           'Dynamic World (product, same points as local)': 'clase_dw_mismos',
           'MLP-CE': 'clase_modelo', 'XGBoost': 'clase_xgboost', 'Random Forest': 'clase_rf', 'LightGBM': 'clase_lgbm',
           'k-NN': 'clase_knn', 'U-Net (scratch)': 'clase_unet_pequena',
           'U-Net ResNet-18 (ImageNet)': 'clase_unet_r18_imagenet', 'U-Net ResNet-18 (random init)': 'clase_unet_r18_aleatoria',
           'Prithvi-EO-2.0-300M-TL (frozen encoder)': 'clase_prithvi'}


def evaluar_puntos(isla):
    cfg = yaml.safe_load((RAIZ / 'configs/validacion_puntos.yaml').read_text())
    rivales = yaml.safe_load((RAIZ / 'configs/rivales_3c.yaml').read_text())['salidas']['metricas']
    base = RAIZ / 'data/reference/validacion'
    datos = validar_etiquetas(pd.read_csv(base / f'tabla_maestra_{isla}.csv'),
                              _leer_etiquetas(base / f'puntos_ciegos_{isla}_etiquetado.csv'))
    pred = pd.read_csv(RAIZ / rivales / f'puntos_ciegos_{isla}.csv').drop(columns='estrato')
    datos = datos.merge(pred, on='point_id', validate='one_to_one')
    local = RAIZ / f'results/metrics/dw_modelo_local/puntos_{isla}_2024.csv'
    if local.exists():
        # regla fijada a priori: clase de la probabilidad media entre escenas; el voto modal es solo una variante
        l = pd.read_csv(local)
        l = l[l.n_escenas > 0][['point_id', 'clase3_prob_media', 'clase3_voto_modal', 'n_escenas']]
        datos = datos.merge(l.rename(columns={'clase3_prob_media': 'clase_dwlocal'}), on='point_id', how='left', validate='one_to_one')
    if 'clase_dwlocal' in datos.columns:  # el producto sobre exactamente los puntos con predicción local, para comparar sin sesgo de muestra
        datos['clase_dw_mismos'] = datos.clase_dw.where(datos.clase_dwlocal.notna())
    filas, omitidos = [], {}
    for nombre, columna in MODELOS.items():
        if columna not in datos.columns:
            omitidos[nombre] = 'sin columna'
            continue
        sub = datos[datos[columna].notna()].copy()
        sub['clase_modelo'] = sub[columna].astype(int)
        omitidos[nombre] = int(len(datos) - len(sub))
        if (sub[sub.clase_real.isin([1, 2, 3])].groupby('estrato').size().reindex(datos.estrato.unique(), fill_value=0) < 2).any():
            omitidos[nombre] = 'puntos insuficientes por estrato (ejecución incompleta)'
            continue
        est = estimar_srs(sub, 'clase_modelo')
        boot = bootstrap_estratificado(sub, 'clase_modelo', cfg['bootstrap_replicas'], cfg['semilla'])
        for m in METRICAS:
            filas.append(dict(isla=isla, modelo=nombre, metric=m, estimate=est[m]['estimacion'],
                              srs_95=est[m]['ic95'], bootstrap_95=boot[m], puntos_sin_prediccion=omitidos[nombre]))
        roca = sub[sub.clase_real == 1]  # conteo crudo en la muestra (no es una estimación poblacional: los estratos no son proporcionales)
        filas.append(dict(isla=isla, modelo=nombre, metric='n_rock_as_water', estimate=int((roca.clase_modelo == 3).sum()),
                          srs_95=None, bootstrap_95=None, puntos_sin_prediccion=omitidos[nombre]))
        filas.append(dict(isla=isla, modelo=nombre, metric='n_rock_reference', estimate=int(len(roca)),
                          srs_95=None, bootstrap_95=None, puntos_sin_prediccion=omitidos[nombre]))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RAIZ / rivales / f'validacion_puntos_{isla}.csv', index=False)
    return tabla, omitidos


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', choices=['isabela', 'fernandina'], required=True)
    t, o = evaluar_puntos(parser.parse_args().isla)
    print(t[t.metric == 'OA'][['modelo', 'estimate', 'bootstrap_95', 'puntos_sin_prediccion']].to_string(index=False))
