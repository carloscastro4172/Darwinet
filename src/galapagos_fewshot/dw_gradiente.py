"""Entropía predictiva y comparación descriptiva entre islas."""
import argparse
import hashlib
import json
import pickle

import numpy as np
import rasterio
import yaml

from .dw_cubo import RAIZ, a_tres_clases
from .dw_datos import cargar_isla
from .dw_evaluacion import metricas_bloques, metricas_nueve_clases
from .mlp import Standardizer, predict_proba


def entropia_predictiva(proba):
    proba = np.asarray(proba)
    return -(proba * np.log(np.maximum(proba, np.finfo('float32').tiny))).sum(axis=1) / np.log(proba.shape[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', choices=['san_cristobal', 'isabela', 'fernandina'], required=True)
    parser.add_argument('--nueve-clases', action='store_true')
    args = parser.parse_args()
    sufijo = '_9c' if args.nueve_clases else ''
    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    modelo_ruta = RAIZ / f'results/models/dw_student_limpio_sce_0{sufijo}.pkl'
    normalizador_ruta = RAIZ / f'results/models/dw_standardizer{sufijo}.json'
    grupo = 'prueba' if args.isla == 'san_cristobal' else 'evaluacion'
    ruta = RAIZ / f'results/metrics/dw_gradiente_{args.isla}{sufijo}.json'
    archivos = [modelo_ruta, normalizador_ruta, RAIZ / 'configs/stage1b.yaml',
                RAIZ / 'src/galapagos_fewshot/dw_gradiente.py', RAIZ / 'src/galapagos_fewshot/dw_datos.py',
                RAIZ / 'src/galapagos_fewshot/dw_evaluacion.py',
                RAIZ / f'data/reference/referencias_{args.isla}_30m.tif',
                RAIZ / f'data/reference/aoi_{args.isla}.geojson',
                RAIZ / ('results/stage1b_registro/particiones_sc.csv' if grupo == 'prueba' else f'results/stage1b_registro/particiones_{args.isla}.csv')]
    archivos += [RAIZ / f'data/interim/dem30/{args.isla}_{c}.tif' for c in ('elevacion', 'pendiente')]
    archivos += [RAIZ / f'data/interim/1b/{args.isla}_2024_{t}.tif' for t in ('calida', 'garua')]
    archivos += [RAIZ / f'data/processed/{c}/{args.isla}_2024.npz' for c in ('dw_cubo', 'dw_limpio')]
    h = hashlib.sha256()
    for archivo in archivos:
        if not archivo.is_file():
            raise FileNotFoundError(f'Falta entrada del gradiente: {archivo}')
        h.update(str(archivo.relative_to(RAIZ)).encode())
        with archivo.open('rb') as f:
            for bloque in iter(lambda: f.read(1024 * 1024), b''):
                h.update(bloque)
    huella = h.hexdigest()
    mapa_ruta = RAIZ / f'results/metrics/dw_gradiente_{args.isla}_mapa{sufijo}.npz'
    if ruta.exists() and mapa_ruta.exists() and json.loads(ruta.read_text()).get('hash') == huella:
        print(f'{args.isla}: reanudado')
        return
    normalizador = Standardizer.from_json(normalizador_ruta)
    with modelo_ruta.open('rb') as f:
        modelo = pickle.load(f)
    datos = cargar_isla(args.isla, [2024], grupo, normalizador)
    proba = predict_proba(modelo, datos['x'], device='cpu')
    pred = proba.argmax(axis=1) + (0 if args.nueve_clases else 1)
    entropia = entropia_predictiva(proba)
    comun = np.isin(datos['referencia'], [1, 2, 3]) & np.isin(datos['cruda'], [1, 2, 3])
    intervalo = cfg['evaluacion']['intervalos']
    comparacion = {}
    for nombre, etiquetas in (('dw_crudo', datos['cruda']), ('estudiante', a_tres_clases(pred) if args.nueve_clases else pred)):
        comparacion[nombre] = metricas_bloques(datos['referencia'][comun], etiquetas[comun],
                                               datos['bloque'][comun], intervalo['remuestreos'], intervalo['semilla'], solo_presentes=args.nueve_clases)
    if args.nueve_clases:
        comparacion['estudiante_dw_crudo_9c'] = metricas_nueve_clases(datos['cruda9'][comun], pred[comun], datos['bloque'][comun], intervalo['remuestreos'], intervalo['semilla'])
        limpio = comun & datos['retenido']
        if limpio.any():
            comparacion['estudiante_dw_limpio_9c'] = metricas_nueve_clases(datos['y9'][limpio], pred[limpio], datos['bloque'][limpio], intervalo['remuestreos'], intervalo['semilla'])
            comparacion['dw_crudo_limpio_9c'] = metricas_nueve_clases(datos['y9'][limpio], datos['cruda9'][limpio], datos['bloque'][limpio], intervalo['remuestreos'], intervalo['semilla'])
    bandas = [0, 100, 300, 600, float('inf')]
    por_elevacion = []
    for inferior, superior in zip(bandas[:-1], bandas[1:]):
        seleccion = (datos['x'][:, 12] >= inferior) & (datos['x'][:, 12] < superior)
        por_elevacion.append({'inferior_m': inferior, 'superior_m': None if np.isinf(superior) else superior,
                              'n': int(seleccion.sum()), 'entropia_media': float(entropia[seleccion].mean()) if seleccion.any() else None})
    por_clase = []
    for clase in (range(proba.shape[1]) if args.nueve_clases else (1, 2, 3)):
        seleccion = pred == clase
        por_clase.append({'clase': clase, 'n': int(seleccion.sum()),
                          'entropia_media': float(entropia[seleccion].mean()) if seleccion.any() else None})
    agua = {}
    for nombre, etiquetas, validos in (('dw_crudo', datos['cruda'], np.isin(datos['cruda'], [1, 2, 3])),
                                      ('dw_limpio', datos['y'], datos['retenido']),
                                      ('referencia', datos['referencia'], np.isin(datos['referencia'], [1, 2, 3]))):
        es_agua = validos & (etiquetas == 3)
        agua[nombre] = {'n_validos': int(validos.sum()), 'n_agua': int(es_agua.sum()),
                        'porcentaje_agua': float(100 * es_agua.sum() / validos.sum()) if validos.any() else None,
                        'porcentaje_agua_bajo_100m': float(100 * (es_agua & (datos['x'][:, 12] < 100)).sum() / es_agua.sum()) if es_agua.any() else None}
    with rasterio.open(RAIZ / f'data/interim/1b/{args.isla}_2024_calida.tif') as f:
        forma = f.shape
    mapa = np.full(forma, np.nan, dtype='float32')
    mapa[datos['fila'], datos['columna']] = entropia
    grupos_adicionales = (['entrenamiento', 'validacion'] if grupo == 'prueba' else ['adaptacion'])
    del datos, proba, pred, entropia
    for grupo_adicional in grupos_adicionales:
        datos_extra = cargar_isla(args.isla, [2024], grupo_adicional, normalizador)
        proba_extra = predict_proba(modelo, datos_extra['x'], device='cpu')
        pred_extra = proba_extra.argmax(axis=1) + (0 if args.nueve_clases else 1)
        h_extra = entropia_predictiva(proba_extra)
        mapa[datos_extra['fila'], datos_extra['columna']] = h_extra
        for resultado_banda in por_elevacion:
            superior = resultado_banda['superior_m']
            seleccion = datos_extra['x'][:, 12] >= resultado_banda['inferior_m']
            if superior is not None:
                seleccion &= datos_extra['x'][:, 12] < superior
            n = int(seleccion.sum())
            anterior = resultado_banda['n']
            if n:
                total = (resultado_banda['entropia_media'] or 0) * anterior + float(h_extra[seleccion].sum())
                resultado_banda['n'] += n
                resultado_banda['entropia_media'] = total / resultado_banda['n']
        for resultado_clase in por_clase:
            seleccion = pred_extra == resultado_clase['clase']
            n = int(seleccion.sum())
            anterior = resultado_clase['n']
            if n:
                total = (resultado_clase['entropia_media'] or 0) * anterior + float(h_extra[seleccion].sum())
                resultado_clase['n'] += n
                resultado_clase['entropia_media'] = total / resultado_clase['n']
        del datos_extra, proba_extra, pred_extra, h_extra
    np.savez_compressed(mapa_ruta, entropia=mapa)
    resultado = {'hash': huella, 'isla': args.isla, 'anio': 2024, 'grupo': grupo,
                 'modelo_semilla': 0, 'comparacion': comparacion, 'agua': agua,
                 'entropia_por_elevacion': por_elevacion, 'entropia_por_clase': por_clase}
    ruta.write_text(json.dumps(resultado, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(ruta)


if __name__ == '__main__':
    main()
